import json
import os

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "cells": [
        {
            "cell_type": "markdown",
            "id": "intro",
            "metadata": {},
            "source": [
                "# ZeroED: Setup & Execution Guide (Kaggle / Google Colab)\n",
                "\n",
                "This notebook sets up and runs **ZeroED** using **DeepSeek V4.1 Flash** (`deepseek-flash`) with **high reasoning effort** via the OpenAI-compatible API.\n",
                "Defaults to the **Rayyan** dataset (or any dataset specified in step 2).\n",
                "\n",
                "### Prerequisites\n",
                "- **API Key**: Add your `DEEPSEEK_API_KEY` in Kaggle Secrets (*Add-ons* → *Secrets*) or Colab Secrets (*🔑 Secrets* tab).\n",
                "- **Environment**: Standard Kaggle / Colab GPU or CPU instance (Kaggle recommended for fastText memory headroom)."
            ]
        },
        {
            "cell_type": "markdown",
            "id": "step1_md",
            "metadata": {},
            "source": [
                "### 1. Clone Repository & Install Dependencies"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "step1_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "import os, shutil\n",
                "\n",
                "# Reset to root (/kaggle/working or /content) to prevent nested ZeroED/ZeroED\n",
                "BASE_DIR = \"/kaggle/working\" if os.path.isdir(\"/kaggle/working\") else \"/content\"\n",
                "os.chdir(BASE_DIR)\n",
                "TARGET_DIR = os.path.join(BASE_DIR, \"ZeroED\")\n",
                "\n",
                "# If directory is corrupted or missing main.py, remove and re-clone cleanly\n",
                "if os.path.isdir(TARGET_DIR) and not os.path.isfile(os.path.join(TARGET_DIR, \"main.py\")):\n",
                "    shutil.rmtree(TARGET_DIR)\n",
                "\n",
                "if not os.path.isdir(TARGET_DIR):\n",
                "    !git clone --depth 1 https://github.com/TuanMinh21/ZeroED.git\n",
                "\n",
                "%cd {TARGET_DIR}\n",
                "\n",
                "# Maintain PyTorch compatibility (setuptools<82)\n",
                "!pip install -q \"setuptools<82\" wheel\n",
                "\n",
                "# Install fasttext (compiled, pre-built wheel, or conda fallback)\n",
                "!pip install -q fasttext || pip install -q fasttext-wheel || conda install -y -q -c conda-forge fasttext\n",
                "\n",
                "# Install remaining dependencies\n",
                "!pip install -q -r requirements.txt\n",
                "\n",
                "print(\"Repository and dependencies ready in:\", os.getcwd())"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "step2_md",
            "metadata": {},
            "source": [
                "### 2. Configure Dataset & DeepSeek API"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "step2_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "from getpass import getpass\n",
                "\n",
                "# Select dataset: 'rayyan' (default), 'hospital', 'beers', 'flights', etc.\n",
                "DATASET = \"rayyan\"\n",
                "\n",
                "# Retrieve DeepSeek API Key from Kaggle/Colab Secrets, or prompt user\n",
                "api_key = \"\"\n",
                "try:\n",
                "    from kaggle_secrets import UserSecretsClient\n",
                "    api_key = UserSecretsClient().get_secret(\"DEEPSEEK_API_KEY\")\n",
                "except Exception:\n",
                "    try:\n",
                "        from google.colab import userdata\n",
                "        api_key = userdata.get(\"DEEPSEEK_API_KEY\")\n",
                "    except Exception:\n",
                "        api_key = os.getenv(\"DEEPSEEK_API_KEY\") or getpass(\"Enter DeepSeek API Key: \")\n",
                "\n",
                "os.environ[\"LLM_API_KEY\"] = api_key\n",
                "os.environ[\"LLM_BASE_URL\"] = \"https://api.deepseek.com\"\n",
                "os.environ[\"LLM_MODEL\"] = \"deepseek-flash\"          # DeepSeek V4.1 Flash\n",
                "os.environ[\"LLM_REASONING_EFFORT\"] = \"high\"         # High reasoning effort\n",
                "os.environ[\"LLM_MAX_TOKENS\"] = \"32768\"              # Sufficient budget for thinking + output\n",
                "os.environ[\"LLM_LOG_FILE\"] = \"llm_calls.jsonl\"\n",
                "\n",
                "print(f\"Configured for dataset: {DATASET} | Model: {os.environ['LLM_MODEL']} | Reasoning Effort: {os.environ['LLM_REASONING_EFFORT']}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "step3_md",
            "metadata": {},
            "source": [
                "### 3. Verify LLM Connection"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "step3_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "# Quick connectivity test with DeepSeek API\n",
                "import utility\n",
                "\n",
                "test_reply = utility.get_ans_from_llm(\"Respond with 'PONG' only.\")\n",
                "print(\"LLM Test Response:\", test_reply.strip())"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "step4_md",
            "metadata": {},
            "source": [
                "### 4. Prepare fastText Embeddings\n",
                "Downloads `cc.en.300.bin` (once) and reduces dimensions to match the dataset column count."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "step4_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "import glob\n",
                "\n",
                "# Run fastText preparation script\n",
                "!python scripts/prepare_fasttext.py $DATASET\n",
                "\n",
                "# Export reduced fastText model path for main pipeline\n",
                "model_files = glob.glob(\"ft_cache/cc.en.*.bin\")\n",
                "if model_files:\n",
                "    os.environ[\"FASTTEXT_MODEL\"] = os.path.abspath(model_files[0])\n",
                "    print(\"Active FASTTEXT_MODEL:\", os.environ[\"FASTTEXT_MODEL\"])\n",
                "else:\n",
                "    print(\"Warning: Reduced fastText model not found in ft_cache/\")"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "step5_md",
            "metadata": {},
            "source": [
                "### 5. Update Run Configuration"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "step5_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "import yaml\n",
                "\n",
                "# Update run_config.yaml with current dataset selection\n",
                "with open(\"run_config.yaml\", \"r\") as f:\n",
                "    cfg = yaml.safe_load(f)\n",
                "\n",
                "cfg[\"data\"][\"datasets\"] = [DATASET]\n",
                "cfg[\"data\"][\"err_rate_list\"] = [\"01\"]\n",
                "cfg[\"model\"][\"api_use\"] = True\n",
                "\n",
                "with open(\"run_config.yaml\", \"w\") as f:\n",
                "    yaml.safe_dump(cfg, f, sort_keys=False)\n",
                "\n",
                "print(f\"Updated run_config.yaml: target dataset = {DATASET}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "step6_md",
            "metadata": {},
            "source": [
                "### 6. Execute ZeroED Pipeline"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "step6_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "# Run main ZeroED error detection pipeline\n",
                "!python main.py --config run_config.yaml"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "step7_md",
            "metadata": {},
            "source": [
                "### 7. Evaluation Results"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "step7_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "# Display evaluation metrics (Precision, Recall, F1)\n",
                "result_files = glob.glob(\"result/pipeline/**/func_det_res.txt\", recursive=True)\n",
                "if result_files:\n",
                "    latest_result = max(result_files, key=os.path.getmtime)\n",
                "    print(f\"Results summary from {latest_result}:\\n\")\n",
                "    with open(latest_result) as f:\n",
                "        print(\"\".join(f.readlines()[:12]))\n",
                "else:\n",
                "    print(\"No results file found yet. Check logs for errors.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "id": "step8_md",
            "metadata": {},
            "source": [
                "### 8. Package & Download Outputs\n",
                "Zips all experimental results, generated rules, and logs for local download."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "id": "step8_code",
            "metadata": {},
            "outputs": [],
            "source": [
                "# Run packaging shell script\n",
                "!bash scripts/package_output.sh $DATASET ..\n",
                "\n",
                "# Trigger browser download in Colab or display link in Kaggle\n",
                "zip_matches = glob.glob(f\"../zeroed_output_{DATASET}_*.zip\")\n",
                "if zip_matches:\n",
                "    target_zip = zip_matches[0]\n",
                "    try:\n",
                "        from google.colab import files\n",
                "        files.download(target_zip)\n",
                "    except Exception:\n",
                "        from IPython.display import FileLink, display\n",
                "        display(FileLink(target_zip))\n",
                "else:\n",
                "    print(\"No zip archive found.\")"
            ]
        }
    ]
}

with open("zeroed_config.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print("zeroed_config.ipynb generated successfully.")
