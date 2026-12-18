cd /tmp/zdr_link
IMG=tione.tencentcloudcr.com/qcloud-ti-platform/notebook-conda-gpu:verl0.6.1-vllm0.11.0-torch2.8-py312-cuda12.8-gpu
PYTHONPATH=/tmp/zdr_link/tikit /usr/bin/python3 -W ignore submit_cpu.py --host infra --name zuodarui-hybS-$(date +%m%d%H%M%S) --gpus 1 --nodes 1 --cpu 16 --memory 22 --image $IMG --image-type CCR --start-cmd "bash /home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126/gs1/run_gpu_job16.sh hybS hybrid_seq2.sh 43 86 129 172 258" --submit 2>&1 | grep -v "warn\|^  "
echo SUBMIT_DONE S
PYTHONPATH=/tmp/zdr_link/tikit /usr/bin/python3 -W ignore submit_cpu.py --host infra --name zuodarui-hybL-$(date +%m%d%H%M%S) --gpus 1 --nodes 1 --cpu 32 --memory 96 --image $IMG --image-type CCR --start-cmd "bash /home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126/gs1/run_gpu_job32.sh hybL hybrid_seq2.sh 344 431 516" --submit 2>&1 | grep -v "warn\|^  "
echo SUBMIT_DONE L
