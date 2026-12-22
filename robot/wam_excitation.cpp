#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <barrett/log.h>
#include <barrett/os.h>
#include <barrett/products/product_manager.h>
#include <barrett/standard_main_function.h>
#include <barrett/systems.h>
#include <barrett/units.h>

#include "lib/cpu_latency.h"
#include "lib/ft_reader.h"
#include "lib/rt_thread.h"
#include "lib/wrist_hold.h"

/* wam_excitation: excitation runs for the dynamics fit (ident/), on a 4- or
 * 7-DOF WAM with libbarrett.
 *
 *   wam_excitation LOG
 *       the built-in 60 s Fourier excitation of J1-J4 (velocity control, the
 *       wrist held at its start); LOG: t q1-q4 tau1-tau4 at 250 Hz. Then the
 *       arm moves to zero and home.
 *   wam_excitation --trajectory FILE [LOG] [FILE LOG ...] [--ft] [--ft-zero S]
 *       plays FILE with position control and logs every joint at 500 Hz
 *       (t q1-qN dq1-dqN tau1-tauN), then moves home. FILE: rows of
 *       t q1-q4 dq1-dq4, or t q1-q7 dq1-dq7 on a 7-DOF arm, at a fixed rate
 *       (experiments/ writes them). With a J1-J4 file a 7-DOF arm's wrist is
 *       held at zero. Refused if a joint leaves its bounds or a joint is faster than
 *       1 rad/s (J1-J4) or 2 rad/s (J5-J7). Several FILE LOG pairs play back
 *       to back in one run (one Shift-Activate, one Enter, one Shift-Idle),
 *       each into its own log; a file that stops early is logged as
 *       LOG_stopped.dat and the files after it are not played.
 *       --ft: also log the wrist's force/torque sensor and its accelerometer
 *       (lib/ft_reader.h): ten more columns, force (N), torque (N m),
 *       acceleration (m/s^2) in the sensor's axes, and a mark: 1 on the
 *       cycles with a new reading, 2 where the sensor was zeroed. It is zeroed
 *       before the file plays and then at rests in the file of 3 s or more,
 *       at most every S seconds (--ft-zero, default 60; 0: only before the
 *       file), since its zero drifts as it warms. After a zero the sensor
 *       reports exactly zero for about 1.4 s.
 *
 * Every run stops, and the arm holds where it is, if a joint leaves its
 * bounds (or, with a file, lags the reference by more than 0.1 rad). The
 * program waits for Shift-Idle before it exits.
 *
 * Notes:
 *  - in the Fourier run the wrist is held at its start angles with the
 *    configured position gains (lib/wrist_hold.h): its velocity loop
 *    oscillated at 7 and 13 Hz;
 *  - J1-J4 are steered back toward the reference position, since velocity
 *    tracking alone let J2 drift out of bounds;
 *  - J4's amplitude is scaled by 0.8 to stay inside its range.
 */

using namespace barrett;

// The control thread, set up by the trajectory system in its first cycle
// (lib/rt_thread.h): the legacy library leaves it non-real-time, so the
// excitation's torques and velocities were computed whenever the thread got
// to run. EXCITATION_RT_CPU=n in the environment pins it to CPU n.
static rt_thread::Report excitationThread;
static bool excitationThreadDone = false;
static void configureExcitationThread() {
    if (!excitationThreadDone) {
        const char* cpu = std::getenv("EXCITATION_RT_CPU");
        rt_thread::configureThisThread(50, (cpu != NULL && cpu[0] != '\0') ? std::atoi(cpu) : -1, &excitationThread);
        excitationThreadDone = true;
    }
}

template <size_t DOF> class FourierTrajectory : public systems::System {
    BARRETT_UNITS_TEMPLATE_TYPEDEFS(DOF);

  public:
    Input<double> timeInput;
    Input<jp_type> feedbackInput;
    Output<jv_type> referenceOutput;

    FourierTrajectory()
        : timeInput(this), feedbackInput(this), referenceOutput(this, &outputValue), faulted(false), is_active(false),
          max_duration(60.0), ref_valid(false), t_prev(0.0) {
        if (DOF == 7) {
            lower_bounds[0] = -2.4;
            upper_bounds[0] = 2.4;
            lower_bounds[1] = -1.8;
            upper_bounds[1] = 1.8;
            lower_bounds[2] = -2.5;
            upper_bounds[2] = 2.5;
            lower_bounds[3] = -0.8;
            upper_bounds[3] = 3.0;
            lower_bounds[4] = -0.5;
            upper_bounds[4] = 0.5;
            lower_bounds[5] = -0.5;
            upper_bounds[5] = 0.5;
            lower_bounds[6] = -0.5;
            upper_bounds[6] = 0.5;
        } else if (DOF == 4) {
            lower_bounds[0] = -2.4;
            upper_bounds[0] = 2.4;
            lower_bounds[1] = -1.8;
            upper_bounds[1] = 1.8;
            lower_bounds[2] = -2.5;
            upper_bounds[2] = 2.5;
            lower_bounds[3] = -0.8;
            upper_bounds[3] = 3.0;
        } else {
            throw std::logic_error("FATAL: FourierTrajectory is strictly defined for 4 and 7 DOF.");
        }

        static const double a_b_q0_full[77] = {
            -0.22453075, -0.06509415, 0.0084825,   0.7463596,   0.04482256,  0.15292831,  0.17945343,  0.13698774,
            0.15005761,  0.40428706,  -0.06912397, 0.64039236,  0.41406122,  -0.05345818, 0.46419411,  0.27601025,
            0.55370932,  0.065848,    0.04071695,  0.41272949,  -0.17373824, 0.89269347,  0.45028845,  -0.26077073,
            0.10794414,  -0.16322598, 0.22051963,  -0.13005116, 0.38388683,  0.93214031,  0.36874565,  0.11058303,
            -0.13207445, 0.39799543,  0.28705749,  0.09974301,  -0.09950086, 0.77226083,  -0.28470714, 0.06468834,
            0.0187677,   -0.05244391, -0.40604485, 0.43133299,  -0.57178278, -0.12185623, 0.51881781,  0.27173848,
            0.15961459,  -0.29374854, 0.2251367,   -0.29917266, 0.09730888,  0.24762081,  0.07477825,  -0.11031733,
            0.08532278,  0.21811307,  -0.10056108, 0.56254872,  -0.02235595, 0.34816564,  -0.24721517, -0.1987875,
            -0.29918626, 0.19194917,  -0.39180923, -0.60461852, 0.00473514,  -0.24540649, -0.24181945, 0.03114698,
            -0.08510632, 1.54641938,  -1.67238949, -0.17570127, 0.5569734};

        typedef Eigen::Matrix<double, K_used, L, Eigen::RowMajor> MatrixKL;
        A = Eigen::Map<const MatrixKL>(a_b_q0_full);
        B = Eigen::Map<const MatrixKL>(a_b_q0_full + OFFSET_B);
        q0 = Eigen::Map<const Eigen::Matrix<double, K_used, 1>>(a_b_q0_full + OFFSET_Q0);

        // NOTE: Reduce factor if joint out of bounds or velocity limit
        // J4's amplitude is scaled down to stay inside its range.
        factors << 1.0, 1.0, 1.0, 0.8;
        for (int l = 0; l < L; ++l) {
            omegas(l) = (l + 1) * 0.314;
        }
    }
    void start(double duration) {
        BARRETT_SCOPED_LOCK(this->getEmMutex());
        max_duration = duration;
        is_active = true;
        faulted = false;
        ref_valid = false;
    }

    bool isActive() const {
        BARRETT_SCOPED_LOCK(this->getEmMutex());
        return is_active;
    }

    bool hasFaulted() const {
        BARRETT_SCOPED_LOCK(this->getEmMutex());
        return faulted;
    }

    const jp_type &lowerBounds() const { return lower_bounds; }
    const jp_type &upperBounds() const { return upper_bounds; }

    void evaluateTrajectory(double t, jp_type &q_full, jv_type &qdot_full) {
        Eigen::Matrix<double, L, 1> C;
        Eigen::Matrix<double, L, 1> S;
        Eigen::Matrix<double, L, 1> C_w;
        Eigen::Matrix<double, L, 1> S_w;

        for (int l = 0; l < L; ++l) {
            double w = omegas(l);
            double wt = w * t;
            double cos_wt = std::cos(wt);
            double sin_wt = std::sin(wt);
            C(l) = cos_wt;
            S(l) = sin_wt;

            C_w(l) = cos_wt / w;
            S_w(l) = sin_wt / w;
        }
        Eigen::Matrix<double, K_used, 1> q_base = A * S_w - B * C_w;
        Eigen::Matrix<double, K_used, 1> qdot_base = A * C + B * S;

        q_full.setZero();
        qdot_full.setZero();

        q_full.template head<K_used>() = (q0.array() + q_base.array()) * factors.array();
        qdot_full.template head<K_used>() = qdot_base.array() * factors.array();
    }

  protected:
    void operate() override {
        configureExcitationThread();
        // Latch the fault state to prevent resuming if the arm bounces back into bounds
        if (faulted) {
            outputValue->setData(&zero_vel);
            return;
        }

        const jp_type &current_pos = feedbackInput.getValue();
        for (size_t i = 0; i < DOF; i++) {
            if (current_pos[i] > (upper_bounds[i] + 0.05) || current_pos[i] < (lower_bounds[i] - 0.05)) {
                printf("Real-time fault: Joint %zu out of bounds.\n", i + 1);
                faulted = true;
                is_active = false;
                outputValue->setData(&zero_vel);
                return;
            }
        }

        double t = timeInput.getValue();

        if (t >= max_duration) {
            is_active = false;
            outputValue->setData(&zero_vel);
            return;
        }

        jp_type q;
        jv_type qdot;
        evaluateTrajectory(t, q, qdot);

        const double decay_duration = 1.0;
        if (t > max_duration - decay_duration) {
            double time_remaining = max_duration - t;
            double scale = 0.5 * (1.0 - std::cos(M_PI * time_remaining / decay_duration));
            qdot = scale * qdot;
        }

        // Velocity tracking alone let J2 drift back 1 rad in 50 s (about
        // 1 Nm unbalanced, well inside its torque limit) and out of bounds. So
        // J1-J4 are also steered toward the reference position: the start plus
        // the integral of the commanded velocity, which follows the final decay.
        if (!ref_valid) {
            q_ref = current_pos;
            t_prev = t;
            ref_valid = true;
        }
        const double dt = t - t_prev;
        t_prev = t;
        for (int i = 0; i < K_used; ++i) {
            q_ref[i] += qdot[i] * dt;
            qdot[i] += POSITION_GAIN * (q_ref[i] - current_pos[i]);
        }

        outputValue->setData(&qdot);
    }

  private:
    typename Output<jv_type>::Value *outputValue;
    bool faulted;
    bool is_active;
    double max_duration;
    bool ref_valid;
    double t_prev;
    jp_type q_ref;

    jp_type lower_bounds;
    jp_type upper_bounds;
    const jv_type zero_vel = jv_type(0.0);

    static constexpr int K_full = 7;
    static constexpr int K_used = 4;
    static constexpr int L = 5;
    static constexpr double POSITION_GAIN = 2.0;  // 1/s, on the J1-J4 position error

    static constexpr int OFFSET_B = K_full * L;
    static constexpr int OFFSET_Q0 = 2 * K_full * L;

    Eigen::Vector4d factors;
    Eigen::Matrix<double, K_used, L> A;
    Eigen::Matrix<double, K_used, L> B;
    Eigen::Matrix<double, K_used, 1> q0;
    Eigen::Matrix<double, L, 1> omegas;
};


/* --trajectory <file> [log]: play a file (experiments/, or python -m
 * cable_ident design) with position control, and log every joint at 500 Hz
 * (t, q1-qN, dq1-dqN, tau1-tauN) for the identification. The file holds
 * t q1-q4 dq1-dq4 at a fixed rate; the other joints hold where they start.
 * The run stops (and the arm holds where it is) if a J1-J4 position leaves
 * the bounds or lags the reference by more than MAX_TRACKING_ERROR. */
static const double MAX_TRACKING_ERROR = 0.1;  // rad
static const double MAX_FILE_SPEED = 1.0;      // rad/s, J1-J4
static const double MAX_WRIST_FILE_SPEED = 2.0;  // rad/s, J5-J7 (files with t q1-q7 dq1-dq7)
typedef Eigen::Matrix<double, 7, 1> FileRow;

struct TrajectoryFile {
    double dt;
    int joints;  // 4 (t q1-q4 dq1-dq4) or 7 (t q1-q7 dq1-dq7)
    std::vector<FileRow> q;
    bool load(const std::string& path) {
        std::ifstream in(path.c_str());
        if (!in) {
            printf("Cannot open %s\n", path.c_str());
            return false;
        }
        std::string line;
        std::vector<double> t;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::istringstream s(line);
            double v[15];
            int n = 0;
            while (n < 15 && (s >> v[n])) {
                ++n;
            }
            const int nj = n >= 15 ? 7 : 4;
            if (n < 9 || (!q.empty() && nj != joints)) {
                printf("%s: every line needs 9 numbers (t q1-q4 dq1-dq4) or 15 (t q1-q7 dq1-dq7)\n", path.c_str());
                return false;
            }
            joints = nj;
            FileRow row = FileRow::Zero();
            for (int i = 0; i < nj; ++i) {
                row[i] = v[1 + i];
            }
            t.push_back(v[0]);
            q.push_back(row);
        }
        if (q.size() < 2) {
            printf("%s: no trajectory\n", path.c_str());
            return false;
        }
        dt = (t.back() - t.front()) / (t.size() - 1);
        if (!(dt > 0.0)) {
            printf("%s: times do not increase\n", path.c_str());
            return false;
        }
        for (size_t k = 1; k < q.size(); ++k) {
            const FileRow step = (q[k] - q[k - 1]).cwiseAbs() / dt;
            if (step.head<4>().maxCoeff() > MAX_FILE_SPEED) {
                printf("%s: J1-J4 faster than %.1f rad/s at t = %.2f s; refused\n", path.c_str(), MAX_FILE_SPEED, t[k]);
                return false;
            }
            if (step.tail<3>().maxCoeff() > MAX_WRIST_FILE_SPEED) {
                printf("%s: J5-J7 faster than %.1f rad/s at t = %.2f s; refused\n", path.c_str(), MAX_WRIST_FILE_SPEED, t[k]);
                return false;
            }
        }
        return true;
    }
    double duration() const { return dt * (q.size() - 1); }
    // True if the file stands still from t for the next `span` seconds (or to its end).
    bool restsFor(double t, double span) const {
        const size_t k0 = std::min((size_t) std::max(0.0, t / dt), q.size() - 1);
        const size_t k1 = std::min((size_t) std::ceil((t + span) / dt), q.size() - 1);
        for (size_t k = k0 + 1; k <= k1; ++k) {
            if ((q[k] - q[k0]).cwiseAbs().maxCoeff() > 1e-9) {
                return false;
            }
        }
        return true;
    }
    FileRow at(double t) const {
        const double x = std::max(0.0, std::min(t / dt, (double) (q.size() - 1)));
        const size_t k = std::min((size_t) x, q.size() - 2);
        const double a = x - k;
        return (1.0 - a) * q[k] + a * q[k + 1];
    }
};

template <size_t DOF> class FilePlayer : public systems::System {
    BARRETT_UNITS_TEMPLATE_TYPEDEFS(DOF);

  public:
    Input<double> timeInput;
    Input<jp_type> feedbackInput;
    Output<jp_type> referenceOutput;

    FilePlayer(const TrajectoryFile &file, const jp_type &start, const jp_type &lower, const jp_type &upper)
        : timeInput(this), feedbackInput(this), referenceOutput(this, &outputValue), file(file), ref(start),
          lower(lower), upper(upper), faulted(false), done(false), ft(NULL), zeroEvery(0.0), lastZero(0.0),
          stillCycles(0), played(0.0) {}
    virtual ~FilePlayer() { this->mandatoryCleanUp(); }

    // Zero the force sensor at rests in the file: once the reference has stood still for 1.5 s, if
    // it stays still while the sensor settles and the last zero is at least `every` seconds old
    // (0: never again after the start).
    void zeroSensorAtRests(FtReader *reader, double every) {
        ft = reader;
        zeroEvery = every;
    }

    bool hasFaulted() const { return faulted; }
    bool isDone() const { return done || faulted; }
    double playedTime() const { return played; }

  protected:
    void operate() override {
        configureExcitationThread();
        const jp_type &fb = feedbackInput.getValue();
        if (!faulted) {
            const double t = timeInput.getValue();
            played = t;
            const FileRow r = file.at(t);
            const int n = std::min(file.joints, (int) DOF);
            bool still = true;
            for (int i = 0; i < n; ++i) {
                still = still && std::fabs(r[i] - ref[i]) < 1e-9;
                ref[i] = r[i];
            }
            stillCycles = still ? stillCycles + 1 : 0;
            if (ft != NULL && zeroEvery > 0.0 && stillCycles == STILL_CYCLES && t - lastZero >= zeroEvery &&
                file.restsFor(t, FtReader::zeroTime())) {
                ft->zero();
                lastZero = t;
            }
            for (int i = 0; i < n; ++i) {
                if (fb[i] > upper[i] + 0.05 || fb[i] < lower[i] - 0.05) {
                    printf("\nReal-time fault: joint %d out of bounds.\n", i + 1);
                    faulted = true;
                } else if (std::fabs(fb[i] - ref[i]) > MAX_TRACKING_ERROR) {
                    printf("\nReal-time fault: joint %d lags the reference by %.3f rad.\n", i + 1, fb[i] - ref[i]);
                    faulted = true;
                }
            }
            if (faulted) {
                ref = fb;  // hold where it is
            }
            done = t >= file.duration();
        }
        outputValue->setData(&ref);
    }

  private:
    typename Output<jp_type>::Value *outputValue;
    const TrajectoryFile &file;
    jp_type ref;
    const jp_type lower, upper;
    bool faulted, done;
    static const int STILL_CYCLES = 750;  // 1.5 s at 500 Hz
    FtReader *ft;
    double zeroEvery, lastZero;
    int stillCycles;
    double played;
};

// One file of a --trajectory run and the log it goes to.
struct Block {
    std::string trajPath, logPath;
    TrajectoryFile file;
};

// Whether a log can be written there, asked before the arm moves: afterwards it would be lost.
static bool canWrite(const std::string &logPath) {
    const std::string probe = logPath + ".probe";
    std::ofstream f(probe.c_str());
    if (!f.is_open()) {
        printf("Cannot write %s: does its folder exist?\n", logPath.c_str());
        return false;
    }
    f.close();
    std::remove(probe.c_str());
    return true;
}

// The pose a file starts at: joints the file does not give (the wrist, with a J1-J4 file) at zero.
template <size_t DOF> typename units::JointPositions<DOF>::type startOf(const TrajectoryFile &file) {
    typename units::JointPositions<DOF>::type start(0.0);
    const FileRow q0 = file.at(0.0);
    for (int i = 0; i < std::min(file.joints, (int) DOF); ++i) {
        start[i] = q0[i];
    }
    return start;
}

template <size_t DOF> void printStart(const char *what, const typename units::JointPositions<DOF>::type &start) {
    printf("%s (J1-J4 %.3f %.3f %.3f %.3f", what, start[0], start[1], start[2], start[3]);
    for (size_t i = 4; i < DOF; ++i) {
        printf(i == 4 ? "; wrist %.3f" : " %.3f", start[i]);
    }
    printf(") ...\n");
}

// Plays one file with the arm holding at its start. Afterwards the arm moves to the next file's
// start (or home after the last) and the log is written. Returns 0 (played), 1 (stopped early,
// arm active) or 2 (stopped early, arm not active). A stopped file's log is LOG_stopped.dat.
template <size_t DOF>
int playBlock(ProductManager &pm, systems::Wam<DOF> &wam, const Block &block, const Block *next,
              const typename units::JointPositions<DOF>::type &lower,
              const typename units::JointPositions<DOF>::type &upper, FtReader *ftReader, double ftZeroEvery) {
    BARRETT_UNITS_TEMPLATE_TYPEDEFS(DOF);
    const TrajectoryFile &file = block.file;
    char tmpFile[] = "/tmp/btXXXXXX";
    if (mkstemp(tmpFile) == -1) {
        printf("ERROR: Couldn't create temporary file!\n");
        return 1;
    }
    systems::Ramp time(pm.getExecutionManager(), 1.0);
    FilePlayer<DOF> player(file, startOf<DOF>(file), lower, upper);
    if (ftReader != NULL) {
        player.zeroSensorAtRests(ftReader, ftZeroEvery);
    }
    // Without --ft the system puts out zeros, nothing is on the bus, and its columns are not written.
    FtLogSystem ftLog(ftReader);
    typedef FtLogSystem::ft_type ft_type;
    typedef boost::tuple<double, jp_type, jv_type, jt_type, ft_type> tuple_type;
    systems::TupleGrouper<double, jp_type, jv_type, jt_type, ft_type> tg;
    systems::PeriodicDataLogger<tuple_type> logger(
        pm.getExecutionManager(),
        new log::RealTimeWriter<tuple_type>(tmpFile, pm.getExecutionManager()->getPeriod()), 1);
    systems::connect(time.output, player.timeInput);
    systems::connect(wam.jpOutput, player.feedbackInput);
    systems::connect(time.output, ftLog.timeInput);
    systems::connect(time.output, tg.template getInput<0>());
    systems::connect(wam.jpOutput, tg.template getInput<1>());
    systems::connect(wam.jvOutput, tg.template getInput<2>());
    systems::connect(wam.jtSum.output, tg.template getInput<3>());
    systems::connect(ftLog.output, tg.template getInput<4>());

    if (ftReader != NULL) {  // the arm is at rest at the file's start
        ftReader->zeroNow();
        btsleep(FtReader::zeroTime());
    }
    systems::connect(tg.output, logger.input);
    wam.trackReferenceSignal(player.referenceOutput);
    time.start();
    printf("Playing %s. Leave the WAM active until this program says the run is over.\n", block.trajPath.c_str());
    for (int tick = 0; !player.isDone(); ++tick) {
        btsleep(0.1);
        if (tick % 50 == 0) {
            printf("\r  %4.0f of %.0f s", player.playedTime(), file.duration());
            fflush(stdout);
        }
    }
    printf("\r  %4.0f of %.0f s\n", player.playedTime(), file.duration());
    btsleep(0.5);
    logger.closeLog();
    time.stop();
    wam.moveTo(wam.getJointPositions());  // hold
    rt_thread::print("Excitation", excitationThread);
    const bool faulted = player.hasFaulted();
    const bool idled = faulted && pm.getSafetyModule()->getMode() != SafetyModule::ACTIVE;
    if (idled) {
        printf("The WAM is not active (Shift-Idle, E-stop or a safety fault on the pendant): the joint fell\n"
               "behind because the motors were off. Note what the pendant shows.\n");
    }
    // After a stop the log is written before anything else, so that it is kept however the run is ended.
    if (!faulted && next != NULL) {
        printStart<DOF>("Done. Moving to the next file's start", startOf<DOF>(next->file));
        wam.moveTo(startOf<DOF>(next->file));
    } else if (!faulted) {
        printf("Done. Moving home ...\n");
        wam.moveHome();
    }

    std::string logPath = block.logPath;
    if (faulted) {
        const size_t dot = logPath.rfind(".dat");
        logPath = (dot == std::string::npos ? logPath : logPath.substr(0, dot)) + "_stopped.dat";
    }
    log::Reader<tuple_type> lr(tmpFile);
    std::ofstream out(logPath.c_str());
    if (!out.is_open()) {
        printf("ERROR: Could not open %s for writing.\n", logPath.c_str());
    } else {
        out.precision(15);
        for (size_t i = 0; i < lr.numRecords(); ++i) {
            tuple_type r = lr.getRecord();
            out << boost::get<0>(r);
            for (size_t j = 0; j < DOF; ++j) out << " " << boost::get<1>(r)[j];
            for (size_t j = 0; j < DOF; ++j) out << " " << boost::get<2>(r)[j];
            for (size_t j = 0; j < DOF; ++j) out << " " << boost::get<3>(r)[j];
            if (ftReader != NULL) {
                for (int j = 0; j < 10; ++j) out << " " << boost::get<4>(r)[j];
            }
            out << "\n";
        }
        printf("Output written to %s.\n", logPath.c_str());
    }
    std::remove(tmpFile);
    return faulted ? (idled ? 2 : 1) : 0;
}

// Plays the files back to back: one Shift-Activate, one [Enter], one Shift-Idle. Every file is
// checked before the arm moves. A stop ends the run; the files after it are not played.
template <size_t DOF>
int playTrajectory(ProductManager &pm, systems::Wam<DOF> &wam, std::vector<Block> &blocks, bool withFt,
                   double ftZeroEvery) {
    BARRETT_UNITS_TEMPLATE_TYPEDEFS(DOF);
    FourierTrajectory<DOF> limits;  // its joint bounds (wrist: +-0.5 rad)
    jp_type lower = limits.lowerBounds(), upper = limits.upperBounds();
    double total = 0.0;
    for (size_t b = 0; b < blocks.size(); ++b) {
        TrajectoryFile &file = blocks[b].file;
        const std::string &trajPath = blocks[b].trajPath;
        if (!file.load(trajPath) || !canWrite(blocks[b].logPath)) {
            return 1;
        }
        if (file.joints == 7 && DOF != 7) {
            printf("%s: a 7-joint file needs a 7-DOF WAM; refused\n", trajPath.c_str());
            return 1;
        }
        const int nFile = std::min(file.joints, (int) DOF);
        for (size_t k = 0; k < file.q.size(); k += 10) {
            for (int i = 0; i < nFile; ++i) {
                if (file.q[k][i] < lower[i] || file.q[k][i] > upper[i]) {
                    printf("%s: J%d leaves its bounds at t = %.2f s; refused\n", trajPath.c_str(), i + 1, k * file.dt);
                    return 1;
                }
            }
        }
        printf("Trajectory %s: %.0f s at %.0f Hz; log %s (all joints, 500 Hz)\n", trajPath.c_str(), file.duration(),
               1.0 / file.dt, blocks[b].logPath.c_str());
        total += file.duration();
    }
    FtReader *ftReader = NULL;
    if (withFt) {
        if (!pm.foundForceTorqueSensor()) {
            printf("--ft: no force/torque sensor found on the bus; refused\n");
            return 1;
        }
        ftReader = new FtReader(pm.getForceTorqueSensor());  // read every cycle without waiting
        if (ftZeroEvery > 0.0) {
            printf("Logging the force/torque sensor and its accelerometer; the sensor is zeroed before each file\n"
                   "plays and at rests of 3 s or more, at most every %.0f s.\n", ftZeroEvery);
        } else {
            printf("Logging the force/torque sensor and its accelerometer; the sensor is zeroed before each file plays.\n");
        }
    }
    wam.gravityCompensate();
    printStart<DOF>("Moving to the first file's start", startOf<DOF>(blocks[0].file));
    wam.moveTo(startOf<DOF>(blocks[0].file));
    btsleep(1.0);
    if (blocks.size() > 1) {
        printf("Press [Enter] to play the %lu files back to back, %.0f min of motion (keep the E-stop at hand)",
               (unsigned long) blocks.size(), total / 60.0);
    } else {
        printf("Press [Enter] to play the trajectory (keep the E-stop at hand)");
    }
    detail::waitForEnter();

    int rc = 0;
    size_t played = 0;
    for (; played < blocks.size() && rc == 0; ++played) {
        if (blocks.size() > 1) {
            printf("=== file %lu of %lu\n", (unsigned long) played + 1, (unsigned long) blocks.size());
        }
        rc = playBlock<DOF>(pm, wam, blocks[played], played + 1 < blocks.size() ? &blocks[played + 1] : NULL, lower,
                            upper, ftReader, ftZeroEvery);
        if (rc == 0 && played + 1 < blocks.size()) {
            btsleep(1.0);
        }
    }
    if (ftReader != NULL) {
        printf("Force sensor: %lu readings, %lu requests unanswered, %lu bus errors; zeroed %lu times.\n",
               ftReader->getReadings(), ftReader->getTimeouts(), ftReader->getErrors(), ftReader->getZeros());
    }
    if (rc != 0) {
        for (size_t b = played; b < blocks.size(); ++b) {
            printf("Not played: %s\n", blocks[b].trajPath.c_str());
        }
    }
    if (rc == 1) {
        printf("The run stopped early. Press [Enter] to move home (or Shift-Idle now, with a hand on the arm).");
        detail::waitForEnter();
        if (pm.getSafetyModule()->getMode() == SafetyModule::ACTIVE) {
            wam.moveHome();
        }
    } else if (rc == 2) {
        printf("The run stopped early.\n");
    }
    printf("The run is over. Shift-Idle the WAM to finish.\n");
    pm.getSafetyModule()->waitForMode(SafetyModule::IDLE);
    return rc != 0 ? 1 : 0;
}

template <size_t DOF> int wam_main(int argc, char **argv, ProductManager &pm, systems::Wam<DOF> &wam) {
    BARRETT_UNITS_TEMPLATE_TYPEDEFS(DOF);
    if (!rt_thread::lockMemory()) {
        printf("Warning: cannot lock the program's memory (mlockall): page faults can delay the loop.\n");
    }
    if (argc > 2 && std::string(argv[1]) == "--trajectory") {
        CpuLatencyHold cpuLatency;
        bool withFt = false;
        double ftZeroEvery = 60.0;
        std::vector<std::string> names;  // FILE LOG [FILE LOG ...]
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "--ft") {
                withFt = true;
            } else if (std::string(argv[i]) == "--ft-zero" && i + 1 < argc) {
                ftZeroEvery = std::atof(argv[++i]);
            } else {
                names.push_back(argv[i]);
            }
        }
        if (names.size() == 1) {
            names.push_back("rbtlog_trajectory.dat");
        }
        if (names.empty() || names.size() % 2 != 0) {
            printf("usage: wam_excitation --trajectory FILE LOG [FILE LOG ...] [--ft] [--ft-zero S]\n");
            return 1;
        }
        std::vector<Block> blocks(names.size() / 2);
        for (size_t b = 0; b < blocks.size(); ++b) {
            blocks[b].trajPath = names[2 * b];
            blocks[b].logPath = names[2 * b + 1];
        }
        return playTrajectory<DOF>(pm, wam, blocks, withFt, ftZeroEvery);
    }
    CpuLatencyHold cpuLatency;  // keeps the CPUs out of deep idle states (lib/cpu_latency.h)

    std::string file_path = "rbtlog_4_dof.dat";
    if (argc > 1) {
        file_path = argv[1];
    }

    // Parse the directory component and create it
    size_t last_slash_idx = file_path.find_last_of('/');
    if (last_slash_idx != std::string::npos) {
        std::string dir_path = file_path.substr(0, last_slash_idx);
        std::string mkdir_cmd = "mkdir -p " + dir_path;
        if (system(mkdir_cmd.c_str()) != 0) {
            printf("Could not create directory structure %s\n", dir_path.c_str());
            return 1;
        }
    }

    if (!canWrite(file_path)) {
        return 1;
    }

    // Initialize temporary binary file for real-time logging
    char tmpFile[] = "/tmp/btXXXXXX";
    if (mkstemp(tmpFile) == -1) {
        printf("ERROR: Couldn't create temporary file!\n");
        return 1;
    }

    wam.gravityCompensate();

    systems::Ramp time(pm.getExecutionManager(), 1.0);
    FourierTrajectory<DOF> trajGen;

    jp_type q_init;
    jv_type qdot_init;
    trajGen.evaluateTrajectory(0.0, q_init, qdot_init);

    wam.moveTo(q_init);
    btsleep(2.0);

    // Hold the wrist where moveTo left it, with the configured position gains,
    // while J1-J4 track the trajectory velocity. The wrist's velocity loop,
    // low-pass filtered at omega_p 10/30/3, oscillated at 7 and 13 Hz with a
    // hand on it, so its velocity gains are zeroed and the hold alone acts.
    const bool holdWrist = (DOF == 7);
    const size_t wristFirst = 4;
    WristHold<DOF> wristHold(wristFirst, wam.getJointPositions(), wam.jpController.getKp(), wam.jpController.getKd(),
                             wam.jpController.getControlSignalLimit());
    if (holdWrist) {
        v_type kp = wam.jvController1.getKp(), ki = wam.jvController1.getKi(), kd = wam.jvController1.getKd();
        for (size_t i = wristFirst; i < DOF; ++i) {
            kp[i] = ki[i] = kd[i] = 0.0;
        }
        wam.jvController1.setKp(kp);
        wam.jvController1.setKi(ki);
        wam.jvController1.setKd(kd);
    }

    typedef boost::tuple<double, jp_type, jt_type> tuple_type;
    systems::TupleGrouper<double, jp_type, jt_type> tg;

    const size_t PERIOD_MULTIPLIER = 2;
    systems::PeriodicDataLogger<tuple_type> logger(
        pm.getExecutionManager(),
        new log::RealTimeWriter<tuple_type>(tmpFile, PERIOD_MULTIPLIER * pm.getExecutionManager()->getPeriod()),
        PERIOD_MULTIPLIER);

    systems::connect(time.output, trajGen.timeInput);
    systems::connect(wam.jpOutput, trajGen.feedbackInput);

    systems::connect(time.output, tg.template getInput<0>());
    systems::connect(wam.jpOutput, tg.template getInput<1>());
    systems::connect(wam.jtSum.output, tg.template getInput<2>());

    printf("Press [Enter] to excite the wam");
    detail::waitForEnter();
    printf("Starting trajectory generation and logging...\n");

    systems::connect(tg.output, logger.input);
    if (holdWrist) {
        systems::connect(wam.jpOutput, wristHold.jpInput);
        systems::connect(wam.jvOutput, wristHold.jvInput);
        systems::connect(wristHold.output, wam.input);
    }
    wam.trackReferenceSignal(trajGen.referenceOutput);
    trajGen.start(60.0);
    time.start();

    while (trajGen.isActive()) {
        btsleep(0.1);
    }

    printf("Stopping...\n");
    logger.closeLog();
    time.stop();
    rt_thread::print("Excitation", excitationThread);

    if (trajGen.hasFaulted()) {
        printf("The run stopped early. Press [Enter] to move to zero and home (or Shift-Idle now).");
        detail::waitForEnter();
    }
    if (holdWrist) {
        systems::disconnect(wam.input);
    }
    wam.idle();
    wam.moveTo(jp_type(0.0));
    wam.moveHome();

    log::Reader<tuple_type> lr(tmpFile);
    std::ofstream out(file_path);

    if (!out.is_open()) {
        printf("ERROR: Could not open %s for writing.\n", file_path.c_str());
    } else {
        out.precision(15);
        const int DOF_WRITE = 4;  // J1-J4 (the wrist is held)

        for (size_t i = 0; i < lr.numRecords(); ++i) {
            tuple_type record = lr.getRecord();

            double t = boost::get<0>(record);
            jp_type pos = boost::get<1>(record);
            jt_type eff = boost::get<2>(record);

            out << t;
            for (size_t j = 0; j < DOF_WRITE; ++j)
                out << " " << pos[j];
            for (size_t j = 0; j < DOF_WRITE; ++j)
                out << " " << eff[j];
            out << "\n";
        }
        out.close();
        printf("Output written to %s.\n", file_path.c_str());
    }

    std::remove(tmpFile);
    wam.idle();

    printf("Shift-Idle the WAM to finish.\n");
    pm.getSafetyModule()->waitForMode(SafetyModule::IDLE);
    return 0;
}
