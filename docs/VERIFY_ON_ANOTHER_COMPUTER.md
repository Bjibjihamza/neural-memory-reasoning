# Verify the package on another computer

**For:** Abderrahimane Elbouk. **Time:** about 45 minutes, mostly waiting. **Needs:** Windows, Python 3.12, about 3 GB of free space, internet. No graphics card.

Work alone, and write down what you see, also if something fails. A failure is a useful result: please do not repair it first.

## 1. Receive the package
Hamza sends the folder `outputs/artifact` (14 files, 172 MB) privately, for example on a USB stick. **Do not put it online.**

Copy it to `C:\verify\package`. Use this short path, not OneDrive. Open PowerShell and check that nothing changed on the way:

```powershell
(Get-FileHash C:\verify\package\SHA256SUMS.txt).Hash
```

Compare the result with the value that Hamza sends **in a separate message**.

## 2. Install

```powershell
Expand-Archive C:\verify\package\code.zip C:\verify
```
```powershell
cd C:\verify\neural-memory-reasoning
```
```powershell
py -3.12 -m venv C:\verify\env
```
```powershell
C:\verify\env\Scripts\python.exe -m pip install -r artifact\requirements.txt
```

If `py -3.12` is not found, install Python 3.12 from python.org. If a package cannot be installed, write down the message and stop.

## 3. Run the checks
Each command must end with **PASS**. The results are also saved in `C:\verify\results.txt`.

**Unpack and check the files** (1 minute):
```powershell
C:\verify\env\Scripts\python.exe artifact\verify_artifacts.py extract C:\verify\package | Tee-Object C:\verify\results.txt -Append
```
```powershell
C:\verify\env\Scripts\python.exe artifact\verify_artifacts.py files | Tee-Object C:\verify\results.txt -Append
```

**Level 1, the numbers of the paper** (about 5 minutes). The line "not checked: UQ.*" is normal before the next step:
```powershell
C:\verify\env\Scripts\python.exe artifact\verify_artifacts.py numbers | Tee-Object C:\verify\results.txt -Append
```

**Download the bAbI data from its source** (11 MB):
```powershell
Invoke-WebRequest https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz -OutFile data\raw\babi_tasks_1-20_v1-2.tar.gz
```

**Level 2, evaluate the 100 models again** (about 10 minutes):
```powershell
C:\verify\env\Scripts\python.exe artifact\verify_artifacts.py evaluate | Tee-Object C:\verify\results.txt -Append
```

**What to expect.** On Hamza's computer, 0 of 1,766,689 predictions were different. On yours, a few may differ, because processors round differently. The program accepts up to 0.1% in each group and says how many it found. "Files identical byte for byte" will probably be lower than 100, and this is fine.

Do **not** start the training commands. They are not part of this check.

## 4. One number by hand
The programs above were written for this project. So compute the primary result once yourself. Each file in `outputs\predictions\lab09_final\test` contains `answers`, `age_shift_20_prediction` and `distractors_20_prediction`.

For `QA2_3-hop_standard_seed42.npz` to `seed46.npz`, compute the accuracy with `age_shift_20_prediction`, minus the accuracy with `distractors_20_prediction`, in percentage points. Please write these few lines of Python yourself, with `numpy.load`.

Then compare with **Table A1 of the PDF, column P**, and compute the mean. Look at the table only after your calculation.

## 5. Read
- The PDF, `reports\paper\main.pdf`, completely.
- `docs\FOLLOWUP_PROTOCOL.md` and `docs\FOLLOWUP_CORRIGENDUM.md`.
- `docs\AUTHOR_REVIEW.md`, and fill in your part.

Questions to keep in mind:
1. Does the text claim more than the tables show?
2. Is every failed or inconclusive result easy to find?
3. Is there a sentence that you would not defend in front of the professor?

## 6. Result form
Send this and `results.txt` to Hamza.

| | |
|---|---|
| Date, processor, Windows version, Python version | |
| SHA-256 of `SHA256SUMS.txt` correct? | |
| `extract`, `files`, `numbers`, `evaluate` | PASS / FAIL for each |
| Different predictions in total | |
| Largest difference of a probability | |
| P by hand: five values and mean | |
| Problems, unclear steps, disagreements with the text | |

The paper may say that a second computer was used **only after** this form is complete.
