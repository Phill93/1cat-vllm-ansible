# 1Cat-vLLM Ansible Role

[![1Cat-vLLM](https://img.shields.io/badge/vLLM-v1.2.2-blue)](https://github.com/1CatAI/1Cat-vLLM)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-green)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Ansible role for deploying **1Cat-vLLM v1.2.2** on Tesla V100 (SM70) GPU clusters.

## Features

- **Automated setup:** CUDA 12.8 → Python 3.12 + Torch 2.10 → Conda env → 1Cat-vLLM wheel
- **Multi-service:** Main LLM, Utility LLM, Image Generation as separate systemd services
- **SM70 optimized:** Flash-V100 attention, TurboMind quantization, MTP4 speculative decoding
- **Idempotent:** Safe to re-run, ansible-galaxy compatible
- **Configurable:** All parameters via role variables (model, TP, ports, GPU memory)

## Supported Models

| Role | Model | Quant | TP | Port |
|------|-------|-------|----|------|
| Main LLM | Qwen3.6-27B | AWQ | 2 | 8000 |
| Utility LLM | Qwen3.5-8B | AWQ | 1 | 8001 |
| Image Gen | FLUX.1-dev | FP16 | 1 | 8002 |

## Requirements

- **GPU:** Tesla V100 32GB (SM70)
- **OS:** Ubuntu 22.04+ / Debian 12+
- **RAM:** 16GB+ recommended
- **Disk:** 50GB+ for models + dependencies
- **Ansible:** 2.14+

## Quick Start

### 1. Clone & Configure

```bash
git clone https://github.com/Phill93/1cat-vllm-ansible.git
cd 1cat-vllm-ansible
cp inventory.yml.example inventory.yml
# Edit inventory.yml with your server IPs and role config
```

### 2. Deploy

```bash
# Deploy to all servers
ansible-playbook -i inventory.yml site.yml

# Deploy to a single server
ansible-playbook -i inventory.yml site.yml --limit server-a
```

### 3. Verify

```bash
# Check services
systemctl status 1cat-vllm-main 1cat-vllm-utility 1cat-vllm-image

# Test endpoints
curl -s http://<server>:8000/v1/models | python -m json.tool
curl -s http://<server>:8001/v1/models | python -m json.tool
curl -s http://<server>:8002/v1/models | python -m json.tool
```

## Inventory Example

```yaml
all:
  children:
    servers:
      hosts:
        server-a:
          ansible_host: 10.0.0.1
          1cat_vllm_roles:
            - main
            - image
        server-b:
          ansible_host: 10.0.0.2
          1cat_vllm_roles:
            - main
            - utility
```

## Role Variables

See [roles/1cat-vllm/defaults/main.yml](roles/1cat-vllm/defaults/main.yml) for all configurable variables.

### Key Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `1cat_vllm_version` | `1.2.2` | 1Cat-vLLM version |
| `1cat_vllm_cuda_version` | `12.8` | CUDA toolkit version |
| `1cat_vllm_python_version` | `3.12` | Python version |
| `1cat_vllm_torch_version` | `2.10` | PyTorch version |
| `1cat_vllm_conda_env` | `1cat-vllm-sm70` | Conda environment name |
| `1cat_vllm_main_model` | `Qwen/Qwen3.6-27B` | Main LLM model |
| `1cat_vllm_main_quantization` | `awq` | Main LLM quantization |
| `1cat_vllm_main_tensor_parallel` | `2` | Main LLM tensor parallelism |
| `1cat_vllm_main_port` | `8000` | Main LLM port |
| `1cat_vllm_main_max_model_len` | `262144` | Main LLM max context (256K) |
| `1cat_vllm_main_max_num_seqs` | `4` | Main LLM max concurrent sequences |
| `1cat_vllm_main_gpu_memory` | `0.85` | Main LLM GPU memory utilization |
| `1cat_vllm_utility_model` | `Qwen/Qwen3.5-8B` | Utility LLM model |
| `1cat_vllm_utility_quantization` | `awq` | Utility LLM quantization |
| `1cat_vllm_utility_tensor_parallel` | `1` | Utility LLM tensor parallelism |
| `1cat_vllm_utility_port` | `8001` | Utility LLM port |
| `1cat_vllm_utility_gpu_ids` | `"2"` | Utility LLM GPU(s) |
| `1cat_vllm_image_model` | `black-forest-labs/FLUX.1-dev` | Image Gen model |
| `1cat_vllm_image_port` | `8002` | Image Gen port |
| `1cat_vllm_image_gpu_ids` | `"2"` | Image Gen GPU(s) |

### Enable MTP4

MTP4 (Multi-Token Prediction) is disabled by default. Enable it by setting:

```yaml
1cat_vllm_mtp_enabled: true
```

This can give +51-88% throughput improvement for Qwen3.6 models.

## Architecture

```
Server A (3× V100)                          Server B (3× V100)
┌─────────────┬─────────────┐               ┌─────────────┬─────────────┐
│ Main LLM    │ Main LLM    │               │ Main LLM    │ Main LLM    │
│ TP2         │ TP2         │               │ TP2         │ TP2         │
│ GPU 0       │ GPU 1       │               │ GPU 0       │ GPU 1       │
├─────────────┤               ├─────────────┤               ├─────────────┤
│ Image Gen   │               │               │ Utility LLM │               │
│ GPU 2       │               │               │ GPU 2       │               │
└─────────────┘               └─────────────┘
```

## Services

Each service is managed by systemd with automatic restart on failure:

| Service | Description | Restart Policy |
|---------|-------------|----------------|
| `1cat-vllm-main` | Main LLM (Qwen3.6-27B-AWQ) | on-failure, 30s delay |
| `1cat-vllm-utility` | Utility LLM (Qwen3.5-8B-AWQ) | on-failure, 30s delay |
| `1cat-vllm-image` | Image Generation (FLUX.1-dev) | on-failure, 30s delay |

## Model Storage

Models are downloaded to `~/.cache/huggingface/hub/` by default. To change:

```yaml
1cat_vllm_model_cache: /path/to/cache
```

## Troubleshooting

### Check GPU status
```bash
nvidia-smi
```

### Check service logs
```bash
journalctl -u 1cat-vllm-main -f
```

### Check vLLM logs
```bash
cat /var/log/1cat-vllm/main.log | tail -100
```

### Common Issues

- **CUDA out of memory:** Reduce `gpu_memory_utilization` or `max_num_seqs`
- **Model not loading:** Check `--trust-remote-code` flag for Qwen models
- **MTP4 not working:** Ensure `VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS=1` is set

## References

- [1Cat-vLLM GitHub](https://github.com/1CatAI/1Cat-vLLM)
- [1Cat-vLLM v1.2.2 Release Notes](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.2.2)
