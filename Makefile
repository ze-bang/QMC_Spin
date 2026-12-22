# Development build: `make build` (CMake build in build/dev: programs, C++ tests, Python module), `make test` (C++ tests
# and the Python tests, one process per test file, against that build), `make examples` (every example against that
# build). Users: `pip install .`.
PY ?= $(shell [ -x .venv/bin/python ] && echo $(CURDIR)/.venv/bin/python || which python3)
B ?= build/dev
JOBS ?= 8
CMAKE_ARGS ?=
DEV = PYTHONPATH=$(CURDIR)/python QMC_CORE_DIR=$(CURDIR)/$(B)/python/qmc_suite QMC_BUILD=$(CURDIR)/$(B)
build:
	cmake -S . -B $(B) -DPython_EXECUTABLE=$(PY) -DCMAKE_BUILD_TYPE=Release $(CMAKE_ARGS) >/dev/null && cmake --build $(B) -j $(JOBS)
test: build
	$(B)/test_core
	PYTHON=$(PY) bash tests/run_python_tests.sh $(B) $(B)/pytest.log $(JOBS)
examples: build
	@for f in examples/0*.py; do echo "== $$f"; $(DEV) $(PY) $$f || exit 1; done
.PHONY: build test examples
