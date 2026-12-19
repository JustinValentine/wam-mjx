#pragma once

/* Keeps every CPU out of its deep idle states while the program runs: the
 * kernel's PM QoS request, /dev/cpu_dma_latency held at 0 us until closed.
 * The deepest state can take about 1 ms to leave, and the 500 Hz loop then
 * wakes up to 1.3 ms late; held at 0, 0.3-1 ms worst. */

#include <fcntl.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>

class CpuLatencyHold {
public:
	CpuLatencyHold() : fd(open("/dev/cpu_dma_latency", O_RDWR)) {
		const int32_t zero = 0;
		if (fd < 0 || write(fd, &zero, sizeof(zero)) != sizeof(zero)) {
			printf("Warning: cannot hold /dev/cpu_dma_latency at 0: deep CPU idle states stay on "
					"(slower UDP between the arms)\n");
		}
	}
	~CpuLatencyHold() {
		if (fd >= 0) {
			close(fd);
		}
	}

private:
	int fd;

	CpuLatencyHold(const CpuLatencyHold&);
	CpuLatencyHold& operator=(const CpuLatencyHold&);
};
