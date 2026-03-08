# Chatbot Design

The AI assistant provides a natural language interface for developers and security teams.

The chatbot uses a **RAG (Retrieval Augmented Generation)** architecture.

Data sources include:

* GitHub repository
* project documentation
* telemetry data
* risk engine outputs

Example queries:

* Who made the last commit?
* Which APIs have the highest risk?
* Explain the digital twin architecture.
* Show anomalies detected today.

The assistant retrieves relevant data and uses an LLM to generate explanations.