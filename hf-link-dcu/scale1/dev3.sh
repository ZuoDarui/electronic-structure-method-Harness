# correctness vs exact K (small), then C43: LinK (with/without QQR) vs exact vs windowed SGX
set -x
D=../..
python -u $D/test_link.py 2 1e-10
python -u $D/test_link.py 6 1e-10
python -u $D/bench_k.py 43 48 1e-9,1e-10 --exact --qqr --sgx
