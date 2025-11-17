# README: Deploying SaulM-7B (GGUF) on Azure ML (CPU-Only)

## Overview

This document provides a step-by-step guide for deploying the quantized `saulm-7b-Q4_K_M.gguf` [Download model from HuggingFace Hub](https://huggingface.co/adarsh-k-tiwari/saulm-7b-grace/) model to an **Azure ML Real-time Endpoint**.

This deployment is specifically engineered for a **low-cost, CPU-only Student Tier** environment (e.g., `Standard_D4_v3` with 16GB RAM and no GPU).

---

## Key Challenge & Expectation: CPU Inference

* **This deployment is SLOW.**
* A 7-billion parameter model is computationally massive. Running it on a CPU (instead of a GPU) is the primary performance bottleneck.
* Expect inference times of **2-5 minutes per request**, depending on the prompt size.
* This setup is intended for **low-cost demonstration and testing**, not for a high-performance production application.

---

## Prerequisites

1.  **Azure ML Workspace:** You must have an active Azure ML Workspace.
2.  **Model File:** You need the quantized GGUF model file: `saulm-7b-Q4_K_M.gguf`.
3.  **Required Files:** You must create the two files listed in the next section (`conda.yaml` and `score.py`) on your local machine.

---

## Required Files

You must create these two files locally before starting the deployment.

### 1. `conda.yaml`

This file defines the custom environment. It uses the classic `azureml-inference-server-http` and `llama-cpp-python` on `python=3.11`, which we found to be the most stable combination.

### 2. `score.py`
This is the inference script that Azure will run. It has been optimized to fit within the 16GB RAM limit by setting n_ctx=4096 and n_batch=1024.

## Deployment Steps (Azure ML Studio)
Follow these three stages precisely.

#### Stage 1: Create the Custom Environment
- In Azure ML Studio, navigate to the Environments tab on the left.
- Click `Create`.
- Settings Page:
    - Name: `saulm-gguf-env`
    - Select environment source: `Start from existing environment`
    - Search for and select: `minimal-py311-inference` (or a similar basic Python 3.11 CPU environment)
    - Click Next
- Customize Page:
    - Click the `conda_dependencies.yaml` tab
    - Delete all the default text in the editor
    - Copy and paste the entire contents of your `conda.yaml` file
    - Click Next, then Create

> Wait. This build will take 10-15 minutes. Do not proceed until the environment's status is "Succeeded".

#### Stage 2: Register the Model
- Navigate to the Models tab on the left
- Click `+ Register` and select `From local files` option from the dropdown
    - Model name: `saulm-7b-quantized`
    - Model type: `Unspecified type`
    - Model files:
        - Click `Browse`
        - Select your `saulm-7b-Q4_K_M.gguf` file from your local machine
    - Click `Register`, then this upload will take several minutes

#### Stage 3: Create the Real-time Endpoint
- Navigate to the Endpoints tab on the left.
- Click `+ Create` and select your model `saulm-7b-quantized`
- Endpoint Page:
    - Endpoint name: `grace-api` (or your preferred name)
    - Click Next
- Model Page:
    - Select model `saulm-7b-quantized` will be displayed
    - Click Next
- Deployment Page:
    - Deployment Name: `saulm-7b-deployment`
    - Scoring Timeout: `180`
- Code + environment Page:
    - "Select a scoring script...": Click Browse and upload your `score.py` file
    - "Select environment":
        - Select environment type: "Custom environments"
        - Find and select your new `saulm-gguf-env` from the list
    - Click Next
- Compute Page:
    - Virtual machine: Click "Select virtual machine"
    - Select a CPU-only VM with 16GB RAM. (e.g., Standard_D4_v3, Standard_E4s_v3). ```Select a GPU instance if you want better performance```
    - Instance Count: `1`
    - Click Next
- Traffic Page:
    - Traffic Allocation %: `100%`
- Review Page:
    - Review all settings and click Create.

![GRACE-API Azure Endpoint](https://github.com/adarsh-k-tiwari/ai-workplace-investigation-tool/blob/week12/backend/assets/grace-api-endpoint.png)
This deployment will take 40-60 minutes. The "Provisioning state" will show "Succeeded" when it is online.

#### Stage 4: API Endpoint
- Open the `grace-api` endpoint and go to `Consume` tab
- Use the `REST endpoint` and `Primary API Key` in your `FastAPI` backend code
![GRACE-API Azure Endpoint](https://github.com/adarsh-k-tiwari/ai-workplace-investigation-tool/blob/week12/backend/assets/grace-api-consume.png)