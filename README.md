# 💰 Currency Forecasting

<p align="center">
  <strong>🚀 Environment Setup Guide</strong>
</p>

Welcome to **Currency Forecasting!**

This guide will help you set up the project on your computer, install all required dependencies, and get everything ready to start working.

Don't worry if you're new to Python or Git — just follow the steps below! 😊

---

## 📌 1. Prerequisites

Before getting started, make sure you have these tools installed:

| Tool | Purpose |
|---|---|
| 🐍 Python 3.12.x | Run the project |
| 🌿 Git | Clone and manage the repository |

**Download links:**

- [🐍 Download Python](https://www.python.org/downloads/)
- [🌿 Download Git](https://git-scm.com/downloads)

> ⚠️ **Important:** We recommend using Python 3.12.x across all team members to keep the development environment consistent.

---

## 📥 2. Clone the Repository

First, open your terminal and download the project from GitHub.

Copy and run this command:

```bash
git clone https://github.com/zaDev-eg/Currency_forecasting.git
```

Now, move into the project directory:

```bash
cd Currency_forecasting
```

🎉 Great! You now have the project on your computer.

---

## 🛠️ 3. Create a Virtual Environment

A **Virtual Environment** keeps the project's libraries separate from other Python projects on your computer.

This helps avoid dependency conflicts and keeps everything organized.

Choose the command according to your operating system:

### 🪟 Windows

```powershell
py -3.12 -m venv .venv
```

### 🍎 macOS / 🐧 Linux

```bash
python3.12 -m venv .venv
```

---

## ⚡ 4. Activate the Virtual Environment

After creating the environment, you need to activate it before installing the project dependencies.

### 🪟 Windows — PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

### 🪟 Windows — Command Prompt (CMD)

```cmd
.venv\Scripts\activate.bat
```

### 🍎 macOS / 🐧 Linux

```bash
source .venv/bin/activate
```

✅ **How do you know it worked?**

You should see `(.venv)` at the beginning of your terminal line.

---

## 📦 5. Upgrade pip

Before installing the libraries, let's make sure `pip` is up to date.

Run:

```bash
python -m pip install --upgrade pip
```

---

## 🚀 6. Install Project Dependencies

Now comes the easy part!

All required libraries are listed in the `requirements.txt` file, so you don't need to install them one by one.

Simply run:

```bash
python -m pip install -r requirements.txt
```

⏳ Wait until the installation finishes. It may take a few minutes depending on your internet connection and computer.

---

## 🔍 7. Verify the Installation

Let's make sure the main libraries were installed successfully.

Run this command:

```bash
python -c "import torch, torchvision, cv2, streamlit, numpy, pandas; print('All libraries installed successfully!')"
```

If you see:

```text
All libraries installed successfully!
```

🎉 Everything is working!

You can also check your PyTorch version and CUDA availability:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

💡 **Note:** `CUDA available: False` is normal if your computer does not have a supported NVIDIA GPU. PyTorch can still run using the CPU.

---

## 🧰 8. Troubleshooting

Having a problem? Here are some common solutions.

### ❌ Python 3.12 is not found

Make sure Python 3.12 is installed correctly.

**Windows:**

```powershell
py --list
```

**macOS / Linux:**

```bash
python3.12 --version
```

### ❌ Requirements file not found

Make sure you are inside the project directory:

```bash
cd Currency_forecasting
```

Then try installing the dependencies again.

### ❌ Virtual environment activation failed

Make sure you created the virtual environment successfully and that you're using the correct activation command for your operating system.

### ❌ PyTorch installation failed

First, upgrade pip:

```bash
python -m pip install --upgrade pip
```

Then try installing PyTorch separately:

```bash
python -m pip install torch torchvision
```

If the problem continues, visit the official PyTorch installation page to get the appropriate command for your operating system and hardware:

🔗 [PyTorch — Get Started](https://pytorch.org/get-started/locally/)

---

## 💡 9. Important Notes

A few things to keep in mind while working on the project:

- ✅ Always activate your virtual environment before working on the project.
- ✅ Use the same Python version (3.12.x) across all team members.
- ❌ Never upload the `.venv` folder to GitHub.
- ❌ Never upload sensitive local files such as `.env`.
- ✅ Always install dependencies using the shared `requirements.txt` file.

---

<p align="center">
  <strong>🎯 You're All Set!</strong>
  <br>
  Your development environment is ready.
  <br>
  Happy Coding! 💻🔥
</p>

<p align="center">
  <a href="https://github.com/zaDev-eg/Currency_forecasting">⭐ Visit the GitHub Repository</a>
</p>