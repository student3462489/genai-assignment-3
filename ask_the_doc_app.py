# Ask the Doc App
# Original tutorial and code structure from Ask the Doc App documentation
# Change from original code: pip install langchain==0.1.0 for compatibility 
# Code collaboration with AI assistance (Claude by Anthropic)
# Course and Instructor: INFS784, Dr David Zeng
# Date: [Today's Date - November 8, 2025]
# Student: [Your Name]

# pip install streamlit langchain==0.1.0 openai tiktoken chromadb # install libraries (same as in requirements.txt)

# From Claude: LangChain reorganized their code in recent versions. OpenAI-specific components moved to `langchain_openai`, and community integrations (like Chroma) moved to `langchain_community`
# correct imports
import streamlit as st # imports streamlit library with the shortcut "st"
from langchain.llms import OpenAI # moved to langchain_openai # imports openai model
from langchain.text_splitter import CharacterTextSplitter # doc chunking tool
from langchain.embeddings import OpenAIEmbeddings # imports embeddings
from langchain.vectorstores import Chroma # imports vector store database "Chroma"
from langchain.chains import RetrievalQA # part of chain that retrieves chunks from CharacterTextSplitter and sends them to OpenAI

# set up custom function 
def generate_response(uploaded_file, openai_api_key, query_text): # custom function called "generate_response" with a series of inputs
    if uploaded_file is not None: # prevents an error if no file is uploaded
        documents = [uploaded_file.read().decode()] # Load raw bin if file is uploaded, convert to text, inserts text in a list wrapper

        # document chunking/splitting
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0) #CTS splits text into chunks, 1000 chars, no overlapping chunks
        texts = text_splitter.create_documents(documents) # implements the splitter, accepting "document" as input

        # Select embeddings:  relationship of related objects vs non-related. Dog-cat are different, where maltese-collie are similar
        embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key) # creates the embeddings vector converter using openai wrapper with key from  envrionment variable

        # Create an embeddings vectorstore from documents
        db = Chroma.from_documents(texts, embeddings) # creates Chroma vector store, then temporarily places doc chunks and numerical vectors into it for future retrieval

        # Create retriever interface for fetch relevant (vector-related) data from the database
        retriever = db.as_retriever() # sets retriever, connects Chroma to Q-A chain in LangChain

        # Create Q-A chain orchestrator
        qa = RetrievalQA.from_chain_type(llm=OpenAI(openai_api_key=openai_api_key), chain_type='stuff', retriever=retriever) # chains together imported Q-A chain using openai and key, chain type stuff that places all retrieved into the prompt at the same time, and provides the retriever into to fetch the appropriate data from the database
        return qa.run(query_text) 

# Page title for app
st.set_page_config(page_title='🦜🔗 Ask the Doc App') # Streamlit global page config and tab settings
st.title('🦜🔗 Ask the Doc App') # browser tab title

# File upload mechanism
uploaded_file = st.file_uploader('Upload an article', type='txt') # creates a file uploader on the streamlit app (official streamlit term is "widget". 'Upload an article is a user instruction, where type=txt determines the supported file type. Widget enables a file selector and shows a file icon when file is uploaded

# Query text asks use to input a question with a placeholder
query_text = st.text_input('Enter your question:', placeholder = 'Please provide a short summary.', disabled=not uploaded_file) # creates an input object for a user question with a text input box that enables when a file is uploaded and disabled with no file. Simple statement: no file upload = no input box, no question allowed

# Form input and query
result = [] # empty python-like list. deletes the api key after submission but retains the response in Chroma
with st.form('myform', clear_on_submit=True): # submits all form widgets simul. with submit button using 'myform' form name, then clears all entries after submit, 
    openai_api_key = st.text_input('OpenAI API Key', type='password', disabled=not (uploaded_file and query_text)) # creates a second text box for api key input. type=password blanks out the key with dots, API key is only enabled when both a file is uploaded and a question is asked, and is disabled when with is absent "disabled=not (uploaded_file and query_text)"
    submitted = st.form_submit_button('Submit', disabled=not(uploaded_file and query_text)) # adds submit button, requires file upload and question for button to enable,
    if submitted and openai_api_key.startswith('sk-'): # checks for submission button clicked and the existence of a valid openai_api_key (startswith('sk_')
        with st.spinner('Calculating...'): # starts a spinning graphic after submit button is pressed and all preconditions are met. Displays "Calculating' message during processing
            response = generate_response(uploaded_file, openai_api_key, query_text) # after three reqs are met (file, key, text) critical tasks learned in class are performed (splitting, embedding, vector storage, retrieval, and LLM text generation) based on previous code calls
            result.append(response) # answer is stored in the result list, copied to Chroma db
            del openai_api_key # only after storing the response is the key deleted

if len(result): # checks the result list for a newly appended response
    st.info(response) # displays the response in an info box
