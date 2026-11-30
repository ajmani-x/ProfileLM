# ProfileLM

A small personalized language model trained to answer questions about a professional profile using QLoRA. This project explores how custom instruction data and training configuration affect a pretrained LLM without RAG or external context at inference time.

## Stack

Python · Qwen2.5-1.5B-Instruct · Unsloth · Hugging Face Transformers / Datasets / TRL · PEFT · PyTorch · Kaggle T4 GPU

## Experiments

| Configuration | V1 | V2 |
| --- | ---: | ---: |
| Training examples | 15 | 100 |
| Epochs | 5 | 10 |
| Optimizer steps | 20 | 250 |
| LoRA rank | 16 | 16 |
| Learning rate | 2e-4 | 2e-4 |
| Quantization | 4-bit | 4-bit |

V1 produced incorrect biographical answers despite decreasing training loss. V2 introduced paraphrased questions, unknown-information examples, a larger dataset, more optimizer updates and learning-rate warmup. Both experiments trained 18,464,768 of 1,562,179,072 parameters (approximately 1.18%). The changes were made together, so their individual effects were not isolated.

## Results

V2 obtained a keyword-match score of **0/7 before fine-tuning and 7/7 after fine-tuning**, using seven held-out question variations. Its logged training loss decreased from 2.912275 at step 5 to 0.000277 at step 250.

Example (from the recorded run):

**Question:** At which institution is Aryan studying?

**Fine-tuned response:** Aryan Ajmani studies at Jaypee Institute of Information Technology, Noida.

The seven questions test paraphrases of known topics, not broad generalization. The strict keyword metric can penalize valid alternative responses, including the base model's appropriate refusal on an unknown-information question. Very low training loss may indicate memorization. These results do not demonstrate 100% general accuracy or factual reliability.

## Run the project

1. Open `training_v2.ipynb` in Kaggle with an NVIDIA GPU and internet access enabled.
2. Run the installation cell and restart the kernel if required.
3. Execute the remaining cells in order to load the quantized model, prepare the dataset, evaluate the baseline, train the adapters and compare outputs.
4. The notebook saves the adapters and tokenizer locally in the Kaggle working directory. Download them separately if desired.

The original notebook uses the working name AryanGPT for some generated artifacts. ProfileLM is the repository name. Dependencies are listed without a complete version lock; the captured run reported Unsloth 2026.11.12, Transformers 5.17.0 and PyTorch 2.11.0+cu130. Compatibility may vary with the runtime.

## Repository files

- `training_v1.ipynb`: initial experiment, including recorded outputs.
- `training_v2.ipynb`: improved experiment, including recorded outputs.
- `dataset.json`: 100 training examples reconstructed from V2's dataset creation cell.
- `results.json`: seven before-and-after responses extracted from the recorded V2 output.
- `training_logs.csv`: 50 logged step/loss pairs extracted from the V2 training table (not the full trainer state).
- `requirements.txt`: Python dependencies.
- `.gitignore`: excludes checkpoints, weights and local secrets.

Model weights are not included. This is an educational fine-tuning experiment, not a production personal-information system.
