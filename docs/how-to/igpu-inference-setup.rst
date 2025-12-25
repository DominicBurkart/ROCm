.. meta::
   :description: Running LLM inference on AMD Ryzen AI iGPUs with ROCm and vLLM
   :keywords: AMD, Ryzen AI, iGPU, APU, ROCm, vLLM, inference, gfx1150, gfx1151, Radeon 890M

************************************************************
Local LLM inference on AMD Ryzen AI iGPUs
************************************************************

This guide explains how to run large language model (LLM) inference on AMD Ryzen AI 300 series integrated GPUs (iGPUs) using ROCm and vLLM.

.. warning::

   AMD Ryzen AI iGPU support for ROCm is **experimental and currently non-functional** for compute workloads. As of ROCm 7.1.1, GPU detection works but memory allocation fails, preventing actual tensor operations and inference. This documentation is provided for future use when support matures. See validation results for details.

.. note::

   **Current Status (ROCm 7.1.1):**

   - ✅ GPU detected by rocminfo (gfx1152)
   - ✅ PyTorch recognizes device via ROCm backend
   - ❌ GPU memory allocation fails (segmentation fault)
   - ❌ Tensor operations do not work
   - ❌ vLLM inference is not functional

   Monitor future ROCm releases (7.2+) for improved gfx1152 support.

Target hardware
===============

This guide covers:

- **AMD Ryzen AI 300 Series APUs** (Strix Point)

  - Ryzen AI 9 HX 375, 370
  - Ryzen AI 7 350

- **GPU Architecture:** RDNA 3.5 (gfx1150, gfx1151, gfx1152)
- **Example iGPU:** AMD Radeon 890M (8-12 Compute Units)
- **Note:** Ryzen AI 7 350 detects as gfx1152 in ROCm 7.1.1

Prerequisites
=============

Hardware requirements
---------------------

- AMD Ryzen AI 300 series APU with integrated Radeon graphics
- Minimum 32GB system RAM (64GB recommended for larger models)
- Linux kernel 6.15 or higher (required for iGPU support)

Software requirements
---------------------

- **Operating System:** Fedora 41+, Ubuntu 24.04+, or RHEL 9.4+
- **Container Runtime:** Docker or Podman
- **Kernel Modules:** AMDGPU driver loaded

Verify prerequisites
--------------------

Check your kernel version:

.. code-block:: bash

   uname -r  # Should be 6.15.0 or higher

Verify AMDGPU driver is loaded:

.. code-block:: bash

   lsmod | grep amdgpu  # Should show amdgpu module loaded

Check DRI render devices exist:

.. code-block:: bash

   ls -la /dev/dri/  # Should show card* and renderD* devices

Setup: Container-based approach (Recommended)
==============================================

The container-based approach provides the most reliable ROCm experience for Ryzen AI iGPUs, as it includes pre-configured ROCm stacks tested by AMD.

Step 1: Pull AMD ROCm/PyTorch image
------------------------------------

Using Docker:

.. code-block:: bash

   docker pull rocm/pytorch:latest

Using Podman (Fedora default):

.. code-block:: bash

   podman pull docker.io/rocm/pytorch:latest

Step 2: Launch container with GPU access
-----------------------------------------

.. code-block:: bash

   # Docker
   docker run -it --device=/dev/kfd --device=/dev/dri \\
     --security-opt seccomp=unconfined --group-add video \\
     rocm/pytorch:latest

   # Podman
   podman run -it --device=/dev/kfd --device=/dev/dri \\
     --security-opt seccomp=unconfined --group-add video \\
     docker.io/rocm/pytorch:latest

.. note::

   - ``--device=/dev/kfd`` - Kernel Fusion Driver for GPU compute
   - ``--device=/dev/dri`` - Direct Rendering Infrastructure devices
   - ``--group-add video`` - Adds video group for GPU access permissions

Step 3: Verify ROCm GPU detection
----------------------------------

Inside the container, check if your iGPU is detected:

.. code-block:: bash

   # Check ROCm recognizes the GPU
   rocminfo | grep -A 5 "gfx"

   # Expected output should show:
   # - GPU agent with gfx1150 or gfx1151
   # - Compute units (CUs)
   # - Memory pools

Step 4: Validate PyTorch ROCm backend
--------------------------------------

Test PyTorch GPU availability:

.. code-block:: python

   import torch

   # Check if ROCm backend is available
   print(f"ROCm available: {torch.cuda.is_available()}")

   # Check device name
   if torch.cuda.is_available():
       print(f"Device: {torch.cuda.get_device_name(0)}")
       print(f"Device count: {torch.cuda.device_count()}")

   # Test simple tensor operation on GPU
   x = torch.rand(1000, 1000, device='cuda')
   y = torch.rand(1000, 1000, device='cuda')
   z = torch.matmul(x, y)
   print(f"Tensor computation successful on: {z.device}")

Expected output:

.. code-block:: text

   ROCm available: True
   Device: AMD Radeon Graphics (gfx1150)
   Device count: 1
   Tensor computation successful on: cuda:0

Installing vLLM in container
=============================

vLLM provides high-performance LLM inference with optimizations for ROCm.

Step 1: Install vLLM
--------------------

Inside the ROCm/PyTorch container:

.. code-block:: bash

   # Install vLLM with ROCm support
   pip install vllm

   # Verify installation
   python -c "import vllm; print(vllm.__version__)"

Step 2: Run minimal inference test
-----------------------------------

Test with a small model to verify vLLM works on your iGPU:

.. code-block:: python

   from vllm import LLM, SamplingParams

   # Load a small model (adjust based on your iGPU memory)
   llm = LLM(
       model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
       dtype="float16",  # Use FP16 for better iGPU performance
       gpu_memory_utilization=0.8  # Reserve 80% of available GPU memory
   )

   # Create sampling parameters
   sampling_params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=50)

   # Run inference
   prompts = ["Hello! How are you?"]
   outputs = llm.generate(prompts, sampling_params)

   for output in outputs:
       print(f"Prompt: {output.prompt}")
       print(f"Generated: {output.outputs[0].text}")

Performance expectations
========================

iGPU vs discrete GPU performance
---------------------------------

AMD Ryzen AI iGPUs have significantly lower compute performance compared to datacenter GPUs:

.. list-table::
   :header-rows: 1
   :widths: 30 25 25 20

   * - GPU Type
     - Compute Units
     - Memory
     - Relative Performance
   * - AMD Radeon 890M (iGPU)
     - 8-12 CUs
     - Shared DDR5
     - 1x (baseline)
   * - AMD Radeon RX 7900 XTX
     - 96 CUs
     - 24GB GDDR6
     - ~8-10x
   * - AMD Instinct MI300X
     - 304 CUs
     - 192GB HBM3
     - ~25-30x

**Recommendations for iGPU inference:**

- Use quantized models (FP16, INT8) to reduce memory bandwidth requirements
- Target small to medium models (≤7B parameters with quantization)
- Batch size of 1 for minimal latency
- Lower context lengths (≤2048 tokens)

Model sizing guidelines
-----------------------

Approximate model sizes that fit in shared system memory:

.. list-table::
   :header-rows: 1
   :widths: 30 25 25 20

   * - Model Size
     - Precision
     - Memory Required
     - Feasible on iGPU?
   * - TinyLlama 1.1B
     - FP16
     - ~2.2GB
     - ✅ Yes
   * - Qwen2.5 0.5B-3B
     - FP16
     - ~1-6GB
     - ✅ Yes
   * - Llama 3.2 1B-3B
     - FP16
     - ~2-6GB
     - ✅ Yes
   * - Mistral 7B
     - INT8 (quantized)
     - ~7GB
     - ⚠️ Marginal
   * - Mistral 7B
     - FP16
     - ~14GB
     - ❌ Slow
   * - Llama 3.1 8B
     - FP16
     - ~16GB
     - ❌ Too large

Troubleshooting
===============

No GPU detected in container
-----------------------------

**Symptom:** ``rocminfo`` shows no GPU agents or ``torch.cuda.is_available()`` returns ``False``

**Solutions:**

1. Verify AMDGPU driver loaded on host:

   .. code-block:: bash

      # On host system
      lsmod | grep amdgpu

2. Check DRI devices are accessible:

   .. code-block:: bash

      # On host system
      ls -la /dev/dri/
      # Should show card* and renderD* devices

3. Ensure proper device passthrough:

   .. code-block:: bash

      # Verify devices are mapped in container
      ls -la /dev/kfd /dev/dri/

4. Check user is in ``video`` group:

   .. code-block:: bash

      # Inside container
      groups  # Should include 'video'

"No HIP GPUs available" error
------------------------------

This typically indicates the iGPU architecture (gfx1150/gfx1151) is not recognized by the ROCm version in the container.

**Solutions:**

1. Use latest ROCm container (7.1+):

   .. code-block:: bash

      podman pull docker.io/rocm/pytorch:rocm7.1-py3.11-pytorch2.6

2. Check if gfx1150 is supported:

   .. code-block:: bash

      # Inside container
      /opt/rocm/bin/rocm_agent_enumerator

vLLM out of memory errors
--------------------------

**Solutions:**

1. Reduce model size - use smaller models or quantized versions
2. Decrease ``gpu_memory_utilization`` parameter (try 0.6-0.7)
3. Lower ``max_num_seqs`` in vLLM engine config
4. Reduce context length (``max_model_len`` parameter)

Known limitations
=================

- **AITER optimizations disabled:** AI Tensor Engine for ROCm (AITER) is designed for MI300X/MI350X series and not applicable to iGPUs
- **Limited FP8 support:** Most iGPUs lack hardware FP8 acceleration available on datacenter GPUs
- **Memory bandwidth:** Shared DDR5 memory has lower bandwidth than GDDR6/HBM, impacting token generation speed
- **Compute unit count:** 8-12 CUs vs 96+ CUs on discrete GPUs limits parallelism

Next steps
==========

For production workloads
------------------------

- Use AMD Instinct MI300X, MI325X, or MI350X series GPUs
- See :doc:`vLLM optimization guide <rocm-for-ai/inference-optimization/vllm-optimization>`

For workstation graphics workloads
-----------------------------------

- See the :doc:`ROCm on Radeon and Ryzen documentation <radeon:index>`

For contributing improvements
------------------------------

- Test additional models and report compatibility
- Submit performance benchmarks to AMD ROCm community forums
- Contribute to ROCm library support for gfx1150/gfx1151

Additional resources
====================

- `AMD ROCm Documentation <https://rocm.docs.amd.com>`_
- `vLLM Documentation <https://docs.vllm.ai>`_
- `ROCm GitHub Repository <https://github.com/ROCm>`_
- Community forums: `Framework Community <https://community.frame.work>`_ (for Ryzen AI 300 hardware)
