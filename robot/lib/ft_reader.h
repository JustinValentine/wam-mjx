#pragma once

/* The Barrett force/torque sensor on the arm's CAN bus, read from the control
 * loop without waiting, for the log (wam_excitation --ft).
 *
 * ForceTorqueSensor::update() is not used: it sends the request and then
 * spins on the bus until both replies are in, which is a late cycle every
 * cycle. Here each cycle takes whatever replies have arrived (the library's
 * non-blocking receive) and, once the last request is answered, sends the
 * next one. A reading is then one cycle old when it is logged. A request left
 * unanswered for TIMEOUT_CYCLES is sent again.
 *
 * The library keeps at most ten unread messages per CAN id and throws when
 * an eleventh arrives, so a request is only sent after the replies to the
 * last one were taken, and late replies are always drained.
 *
 * The sensor's accelerometer is asked for in the same way, with a request of
 * its own, right after the force and torque.
 *
 * Zeroing. The sensor drifts as it warms, so it can be zeroed again during a
 * run: zero() sends one message from the loop, after that cycle's reading was
 * taken, and poll() returns 2 on that cycle, so the log shows where each zero
 * falls. The sensor then reports exactly zero while it settles (1.4 s on the
 * one measured, ZERO_TIME allows 1.5 s), and its readings start from zero
 * after that: zero it only where the arm rests that long. */

#include <exception>

#include <barrett/bus/abstract/communications_bus.h>
#include <barrett/math/matrix.h>
#include <barrett/products/force_torque_sensor.h>
#include <barrett/products/puck.h>
#include <barrett/systems/abstract/system.h>
#include <barrett/thread/abstract/mutex.h>

class FtReader {
public:
	static const int TIMEOUT_CYCLES = 10;  // 20 ms

	explicit FtReader(barrett::ForceTorqueSensor* fts)
		: bus(fts->getPuck()->getBus()), id(fts->getPuck()->getId()),
		  propId(barrett::Puck::getPropertyId(barrett::Puck::FT, barrett::Puck::PT_ForceTorque, 0)),
		  accelPropId(barrett::Puck::getPropertyId(barrett::Puck::A, barrett::Puck::PT_ForceTorque, 0)),
		  pending(false), haveForce(false), haveTorque(false), waited(0), accelPending(false), accelWaited(0),
		  zeroAsked(false), readings(0), timeouts(0), errors(0), zeros(0) {
		for (int k = 0; k < 3; ++k) lastForce[k] = lastTorque[k] = lastAccel[k] = 0.0;
	}

	/* Zero the sensor on the next cycle (from the control thread). */
	void zero() { zeroAsked = true; }
	/* Zero it now, before the loop reads it; wait ZERO_TIME afterwards. */
	void zeroNow() {
		barrett::Puck::setProperty(bus, id, propId, 0);
		++zeros;
	}
	static double zeroTime() { return 1.5; }  // s

	/* Once per cycle. force, torque, accel keep their last values; returns
	 * 1 on the cycles with a new force and torque, 2 on a cycle after whose
	 * reading the sensor was zeroed, else 0. */
	int poll(double* force, double* torque, double* accel) {
		bool fresh = false;
		bool zeroed = false;
		try {
			BARRETT_SCOPED_LOCK(bus.getMutex());
			barrett::ForceTorqueSensor::ForceParser::result_type f;
			barrett::ForceTorqueSensor::TorqueParser::result_type t;
			barrett::ForceTorqueSensor::AccelParser::result_type a;
			for (int i = 0; i < DRAIN_LIMIT; ++i) {  // every reply that has arrived; the newest is kept
				const int ret = barrett::Puck::receiveGetPropertyReply<barrett::ForceTorqueSensor::ForceParser>(
						bus, id, propId, &f, false, true);
				if (ret == 0) {
					for (int k = 0; k < 3; ++k) lastForce[k] = f[k];
					haveForce = true;
				} else if (ret > 0) {  // 1: none waiting; else a bus error
					if (ret != 1) ++errors;
					break;
				}  // < 0: a malformed reply, dropped
			}
			for (int i = 0; i < DRAIN_LIMIT; ++i) {
				const int ret = barrett::Puck::receiveGetPropertyReply<barrett::ForceTorqueSensor::TorqueParser>(
						bus, id, propId, &t, false, true);
				if (ret == 0) {
					for (int k = 0; k < 3; ++k) lastTorque[k] = t[k];
					haveTorque = true;
				} else if (ret > 0) {
					if (ret != 1) ++errors;
					break;
				}
			}
			bool gotAccel = false;
			for (int i = 0; i < DRAIN_LIMIT; ++i) {
				const int ret = barrett::Puck::receiveGetPropertyReply<barrett::ForceTorqueSensor::AccelParser>(
						bus, id, accelPropId, &a, false, true);
				if (ret == 0) {
					for (int k = 0; k < 3; ++k) lastAccel[k] = a[k];
					gotAccel = true;
				} else if (ret > 0) {
					if (ret != 1) ++errors;
					break;
				}
			}
			if (pending && haveForce && haveTorque) {
				fresh = true;
				pending = false;
				++readings;
			} else if (pending && ++waited > TIMEOUT_CYCLES) {
				++timeouts;
				pending = false;
			}
			if (accelPending && (gotAccel || ++accelWaited > TIMEOUT_CYCLES)) {
				accelPending = false;
			}
			if (zeroAsked) {  // before the next request, so the next reading is from zero
				barrett::Puck::setProperty(bus, id, propId, 0);
				zeroAsked = false;
				zeroed = true;
				++zeros;
			}
			if (!pending) {
				haveForce = haveTorque = false;
				waited = 0;
				if (barrett::Puck::sendGetPropertyRequest(bus, id, propId) == 0) {
					pending = true;
				} else {
					++errors;
				}
			}
			if (!accelPending) {
				accelWaited = 0;
				if (barrett::Puck::sendGetPropertyRequest(bus, id, accelPropId) == 0) {
					accelPending = true;
				} else {
					++errors;
				}
			}
		} catch (const std::exception&) {
			++errors;  // the run goes on without the sensor
		}
		for (int k = 0; k < 3; ++k) {
			force[k] = lastForce[k];
			torque[k] = lastTorque[k];
			accel[k] = lastAccel[k];
		}
		return zeroed ? 2 : (fresh ? 1 : 0);
	}

	unsigned long getReadings() const { return readings; }
	unsigned long getTimeouts() const { return timeouts; }
	unsigned long getErrors() const { return errors; }
	unsigned long getZeros() const { return zeros; }

private:
	static const int DRAIN_LIMIT = 12;

	const barrett::bus::CommunicationsBus& bus;
	const int id, propId, accelPropId;
	bool pending, haveForce, haveTorque;
	int waited;
	bool accelPending;
	int accelWaited;
	bool zeroAsked;
	unsigned long readings, timeouts, errors, zeros;
	double lastForce[3], lastTorque[3], lastAccel[3];
};

/* The sensor as a system, for the logger: force (3, N), torque (3, N m),
 * accelerometer (3, m/s^2), all in the sensor's axes, and a mark: 1 on the
 * cycles with a new force and torque, 2 where the sensor was zeroed after the
 * row's reading, else 0. Without a sensor (reader NULL) all zeros. */
class FtLogSystem : public barrett::systems::System {
public:
	typedef barrett::math::Vector<10>::type ft_type;

	Input<double> timeInput;  // only so that it runs every cycle the log does
	Output<ft_type> output;

	explicit FtLogSystem(FtReader* reader) : timeInput(this), output(this, &outputValue), reader(reader) {
		value.setZero();
	}
	virtual ~FtLogSystem() { this->mandatoryCleanUp(); }

protected:
	virtual void operate() {
		if (reader != NULL) {
			double f[3], t[3], a[3];
			const int mark = reader->poll(f, t, a);
			for (int k = 0; k < 3; ++k) {
				value[k] = f[k];
				value[3 + k] = t[k];
				value[6 + k] = a[k];
			}
			value[9] = mark;
		}
		outputValue->setData(&value);
	}

private:
	Output<ft_type>::Value* outputValue;
	FtReader* reader;
	ft_type value;
};
