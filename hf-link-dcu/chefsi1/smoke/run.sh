B_DIR=/home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126/chefsi1
export CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_PATH=/tmp/zdr_link/nvcache CUDA_CACHE_MAXSIZE=4294967296
export PYTHONPATH=/home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126/chefsi1:/home/tione/notebook/home/zuodarui/fieldquantum/pylibs/gpu4pyscf:/home/tione/notebook/home/zuodarui/fieldquantum/pylibs_pyscf214
for nc in $@; do /usr/bin/python3 -u $B_DIR/run_hybrid_link.py $nc 1e-12 chefsi > hyb2_c$nc.log 2>&1; done
