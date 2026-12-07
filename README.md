# Tiny Shakespeare Memory Duel: Elman vs. Jordan RNN

Empirical comparison of two classic recurrent neural network architectures — the **Elman Network** (hidden-state feedback) and the **Jordan Network** (output-distribution feedback) — on character-level language modeling using the **Tiny Shakespeare** dataset in PyTorch.

---

## Architecture Comparison

- **Elman RNN:** Feeds the previous hidden state **h**<sub>t−1</sub> back into the hidden layer:

  > **h**<sub>t</sub> = tanh(W<sup>IH</sup> **x**<sub>t</sub> + W<sup>HH</sup> **h**<sub>t−1</sub>), &nbsp;&nbsp; **y**<sub>t</sub> = softmax(W<sup>HO</sup> **h**<sub>t</sub>)

- **Jordan RNN:** Feeds the previous step's softmax output probability vector **y**<sub>t−1</sub> back into the hidden layer:

  > **h**<sub>t</sub> = tanh(W<sup>IH</sup> **x**<sub>t</sub> + W<sup>C</sup> **y**<sub>t−1</sub>), &nbsp;&nbsp; **y**<sub>t</sub> = softmax(W<sup>HO</sup> **h**<sub>t</sub>)

---

## Experimental Setup

- **Dataset:** `data/tiny-shakespeare.txt` (1,115,394 total characters; first **30%** = 334,618 characters used, 63 unique characters in slice)
- **Sequence Construction:** `SEQ_LENGTH = 50`, `STRIDE = 25` → 13,383 sequences (90% train / 10% validation)
- **Model Hyperparameters:** Embedding dim `128`, hidden size `128`, dropout `0.1`, gradient clipping `max_norm = 1.0`
- **Optimizer & Training:** `Adam` (`lr = 0.005`, `weight_decay = 1e-5`), `batch_size = 128`, `20` epochs, Cross-Entropy loss

---

## Results

| Metric | Elman (Train) | Elman (Val) | Jordan (Train) | Jordan (Val) |
| :--- | :---: | :---: | :---: | :---: |
| **Loss (20 epochs)** | `1.7250` | `1.8293` | `2.0303` | `2.1435` |
| **Character Accuracy** | `0.4888` | `0.4691` | `0.3930` | `0.3760` |
| **Validation Perplexity** | — | **`6.23`** | — | `8.53` |

### Validation Curves & Perplexity

![Elman vs Jordan Validation Curves](report/figures/comparison_curves.png)

![Validation Perplexity Comparison](report/figures/perplexity_bar.png)

### Key Takeaways

- **Convergence & Accuracy:** Hidden-state recurrence enables the Elman network to converge significantly faster and reach lower validation perplexity (`6.23` vs. `8.53`) than output-probability recurrence.
- **Temperature Sampling (`T ∈ {0.4, 0.8, 1.2}`):** From the seed `"QUEEN: So, let's go."`, low temperature (`0.4`) yields conservative but repetitive phrases, moderate temperature (`0.8`) balances structure and variety, and high temperature (`1.2`) increases diversity while hurting coherence—where Elman still preserves Shakespearean speaker labels (`GLOUCESTER:`, `COMINIUS:`, `SICINIUS:`) better than Jordan.

---

## Repository Structure

```text
.
├── data/
│   └── tiny-shakespeare.txt                  # Tiny Shakespeare character corpus
├── models/
│   ├── elman_model.pth                       # Trained Elman RNN state dict
│   └── jordan_model.pth                      # Trained Jordan RNN state dict
├── notebooks/
│   └── elman_vs_jordan_shakespeare.ipynb     # Full PyTorch training, evaluation & generation
├── report/
│   ├── figures/
│   │   ├── comparison_curves.png
│   │   ├── elman_curves.png
│   │   ├── jordan_curves.png
│   │   └── perplexity_bar.png
│   ├── report.tex                            # LaTeX report source
│   └── report.pdf                            # Compiled 6-page analysis report
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Getting Started

1. **Clone the repository** and enter the project directory:
   ```bash
   git clone <your-repo-url>
   cd <repo-name>
   ```

2. **Install dependencies** (recommended inside a virtual environment):
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook**:
   ```bash
   jupyter notebook
   ```
   Open `notebooks/elman_vs_jordan_shakespeare.ipynb` and run the cells sequentially. The notebook automatically resolves `data/tiny-shakespeare.txt` and saves trained weights to `models/`.

4. *(Optional)* **Recompile the LaTeX report**:
   ```bash
   cd report
   pdflatex report.tex
   pdflatex report.tex
   ```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
