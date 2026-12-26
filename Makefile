ARCH ?= sm_120
NVCC ?= nvcc
NVCCFLAGS ?= -O3 -std=c++17 -cudart static -gencode arch=compute_120,code=$(ARCH) -gencode arch=compute_120,code=compute_120 -Xcompiler -Wall,-Wextra

all: blackwell_xid79_repro

blackwell_xid79_repro: blackwell_xid79_repro.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

clean:
	rm -f blackwell_xid79_repro

.PHONY: all clean
