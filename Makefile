CXX ?= $(shell which x86_64-conda-linux-gnu-g++ 2>/dev/null || which g++ 2>/dev/null)
CXXFLAGS := -O3 -std=c++17 -fPIC -shared -Wall -Wextra -fopenmp -march=native

.PHONY: all solver validate designs pcb plots clean

all: solver

solver: sim/libfdtd.so

sim/libfdtd.so: sim/fdtd_solver.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

validate: solver
	python3 sim/run_validation.py

designs: solver
	python3 sim/design_ifa_2g45.py
	python3 sim/design_patch_array_5g8.py

pcb:
	python3 pcb/generate_pcb.py

openems:
	python3 sim/export_openems.py

clean:
	rm -f sim/libfdtd.so
