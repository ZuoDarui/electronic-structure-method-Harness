IMG=tione.tencentcloudcr.com/qcloud-ti-platform/notebook-conda-gpu:verl0.6.1-vllm0.11.0-torch2.8-py312-cuda12.8-gpu
cd /tmp/zdr_link
PYTHONPATH=/tmp/zdr_link/tikit /usr/bin/python3 -W ignore submit_cpu.py --host infra --name zuodarui-abtest1-$(date +%m%d%H%M%S) --gpus 1 --nodes 1 --cpu 48 --memory 256 --image $IMG --image-type CCR --start-cmd "bash /home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126/ab1/ab_job.sh ab1 43 86 129 172 258 344 431 516" --submit 2>&1 | grep -v "warn\|^  "
echo SUBMIT_DONE $(date -Is)
