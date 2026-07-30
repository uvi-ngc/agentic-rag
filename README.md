# Agentic-RAG

### Pre-requisites
1. uv package manager
2. car manuals
3. google gemini api key
4. "chafa" a terminal image viewer
4. a terminal that supports chafa

### Intialization
1. run uv sync from root directory of repository
2. open .env file and add a api key
3. activate python enivronment
3. run `python ./scripts/database_init.py`
	- this will create a directory named 'database' in the root directory of the repository.

### Chat with model
1. run `python ./main.py`

Console should now be entering into a chat mode with Gemini.