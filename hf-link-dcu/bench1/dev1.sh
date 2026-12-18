# correctness vs exact K, then C43 accuracy/time scan (LinK taus, exact, SGX)
set -x
D=../..
python -u $D/test_link.py 2 1e-10
python -u $D/test_link.py 6 1e-10
python -u $D/bench_k.py 43 48 1e-8,1e-9,1e-10,1e-11 --exact --sgx
