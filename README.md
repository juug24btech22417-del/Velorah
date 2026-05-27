# 📝 Velorah: Intelligent Document Summariser

Velorah is a modern, blazing-fast document summarizer built with [React](https://react.dev/), [TypeScript](https://www.typescriptlang.org/), and [Vite](https://vitejs.dev/).  
Effortlessly summarize documents using your choice of local or remote AI models!

---

## ✨ Features

- **Auto-Detect Local Models:**  
  Instantly finds compatible language models available on your device for summarization—no extra setup needed.
- **Custom API Integration:**  
  Easily configure third-party APIs (like OpenAI, Cohere, Ollama, LM Studio, etc.) for remote summarization.
- **Simple, Clean UI:**  
  Paste or upload documents, pick a model, and summarize with just a click.
- **Privacy-First:**  
  All local document processing stays on your device unless you select an external API.
- **Fast & Lightweight:**  
  Powered by Vite for a snappy developer and user experience.
- **Extensible:**  
  Modular design allows for easy future model and feature additions.

---

## 🚀 Getting Started

### Prerequisites

- Node.js >= 18.x
- Yarn or npm
- For local model functionality: Supported models installed on your device (e.g., Ollama, LM Studio)

### Installation

```bash
git clone https://github.com/juug24btech22417-del/Velorah.git
cd Velorah
npm install
# or
yarn
```

### Running Locally

```bash
npm run dev
# or
yarn dev
```

Open [http://localhost:5173](http://localhost:5173) to view the app.

---

## 🛠️ Usage

1. **Open Velorah in your browser.**
2. **Paste or upload** your document/text.
3. **Select a Model:**
   - Auto-detection surfaces available local models for you to choose from.
   - Or **Paste an API URL/key** for popular remote LLM services (OpenAI, Cohere, etc.).
4. **Click "Summarize"**—see instant results!

---

## 📸 Screenshots

<!-- Replace with your own screenshots -->
![Velorah - Model Selection](assets/screenshots/model-selection.png)
![Velorah - Result](assets/screenshots/result.png)

---

## ⚡ Supported Models/APIs

- Ollama (Local)
- LM Studio (Local)
- OpenAI GPT family (API)
- Cohere API
- More coming soon!

---

## 🧩 Extending & Contributing

Velorah is open for contributions!

- **Add support for new models** (local or remote).
- **Improve the summarization workflow or UI.**
- **Fix bugs, improve docs, or request features!**

See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙋‍♂️ Contact

Made by [Your Name Here].  
Questions? Suggestions?  
Open an issue or reach out at [your-email@example.com].

---

> **Built with ❤️ using React + Vite + TypeScript**
