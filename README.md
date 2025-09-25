# POTSA: Cross-Lingual Speech Alignment Framework for Low-Resource Speech-to-Text Translation

Open-source code release for our ICASSP 2026 paper:  
**"POTSA: Cross-Lingual Speech Alignment Framework for Low-Resource Speech-to-Text Translation"**  


## 📌 Introduction

POTSA is a **cross-lingual speech alignment framework** designed to bridge **high- and low-resource translation gaps** in S2TT. 

Key features:
- 🔗 **Cross-lingual alignment** with token-level OT constraints on a Q-Former.  
- 🎙️ **Bias Compensation module** for robust multilingual representation initialization.  
- 📚 **Layer scheduling strategy** to maximize semantic alignment.  
- 🛠️ Modular implementation for **inference and evaluation** (⚡ training code will be released soon).  


## 🚀 Installation

```bash
git clone https://github.com/Sslnon/POTSA.git
cd POTSA
conda create -n potsa python=3.10
conda activate potsa
pip install -r requirements.txt
```
download qformer ckpt from https://huggingface.co/ssinon/POSTA-Qformer

## 🧪 Usage
### Inference
```bash
bash infer_enzh.sh
```