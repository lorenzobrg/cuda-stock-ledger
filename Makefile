NVCC ?= nvcc

stock-ledger: stock_ledger.cu
	$(NVCC) -O2 -std=c++17 $< -o $@
