# Stock movement reconciliation

Groups generated stock movements by warehouse and SKU, then calculates net units and event counts. Each input record is a movement. Multiple movements for the same key are summed. A positive delta is a receipt and a negative delta is a dispatch.

```sh
make
./stock-ledger 262144
```

The event count defaults to 262,144. The app writes `movements-preview.csv` and `balances.csv`. CUDA Thrust sorts packed warehouse/SKU keys and reduces matching records. A CPU map checks every output group. Requires an NVIDIA GPU and the CUDA Toolkit.

The saved L4 run matched all 2,048 warehouse/SKU groups. The log and both CSVs are in `evidence/`.

![Net stock change per warehouse](evidence/net-by-warehouse.png)

## References

- [CUDA Advanced Libraries](https://www.coursera.org/learn/cuda-advanced-libraries) (Coursera, Johns Hopkins GPU Programming Specialization)
- [Thrust](https://github.com/NVIDIA/cccl/tree/main/thrust), part of NVIDIA CCCL
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
