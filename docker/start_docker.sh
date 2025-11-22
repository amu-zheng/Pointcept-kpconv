docker run -it --rm \
	--gpus all \
	-p 2222:212 \
	-v /data:/data \
	--shm-size=4g \
	pointcept/pointcept:v1.6.0-pytorch2.5.0-cuda12.4-cudnn9-devel \
	bash
	
