source ~/miniforge3/bin/activate pyscf
python -c "import link_k; print(link_k.build_library(force=True))"
OMP_NUM_THREADS=8 python test_link.py 2 1e-10
OMP_NUM_THREADS=8 python test_link.py 6 1e-10
echo DONE
