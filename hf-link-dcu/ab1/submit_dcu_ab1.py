import importlib.util, json, time
spec = importlib.util.spec_from_file_location("s", "/tmp/zdr_link/submit_training_task_vpc.py")
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
import tikit

key = s.load_key()
c = tikit.Client(key["secret_id"], key["secret_key"], key["region"])

ref = c.describe_training_task("train-1739292342164925184").TrainingTaskDetail
name = "zuodarui-abtest1-bw1000-" + time.strftime("%m%d%H%M")
cmd = "bash /home/tione/notebook/home/zuodarui/fieldquantum/hf-link-torch-20261126/ab1/dcu_ab1_job.sh ab1_dcu 43 86 129 172 258 344 431 516"

framework = tikit.models.FrameworkInfo.new_custom(
    training_mode=ref.TrainingMode or "DDP",
    image_type="CCR",
    image_url=ref.ImageInfo.ImageUrl,
)
resource = tikit.models.ResourceConfigInfo.new_prepaid(
    cpu=48,
    memory=256,
    gpu=1,
    gpu_type="HCC-BW1000",
    instance_num=1,
)
mount = tikit.models.TrainingDataConfig.new_mount_cfs(
    "cfs-rrb9co3h", "/", "/home/tione/notebook"
)
mount.DataSourceUsage = "OUTPUT"

resp = c.create_training_task(
    name,
    framework=framework,
    cos_output="",
    worker_resource=resource,
    code_package_path="",
    input_data_config=[mount],
    worker_start_cmd=cmd,
    resource_group_id=ref.ResourceGroupId,
    remark=name,
    log_enable=False,
    vpc_id=getattr(ref, "VpcId", None) or "vpc-rlccbfye",
    sub_net_id=getattr(ref, "SubnetId", None) or "subnet-9u78l1w3",
    enable_rdma=False,
    restart_limit=0,
)
print(json.dumps({"submit": "created", "task_id": resp.Id, "name": name, "cmd": cmd}))
