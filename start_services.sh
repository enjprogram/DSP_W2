# #!/bin/bash
# # Start both Jupyter Notebook and Streamlit

# # Start Jupyter Notebook in background
# jupyter notebook --ip=0.0.0.0 --port=8888 --allow-root &

# # Start Streamlit app
# streamlit run app/app.py --server.port=8501 --server.address=0.0.0.0

# #!/bin/bash
# # Make sure this script is executable: chmod +x start_services.sh

# # Start Jupyter Notebook in background
# jupyter notebook --ip=0.0.0.0 --port=8888 --allow-root --no-browser &

# # Start Streamlit app
# streamlit run app/app.py --server.port=8501 --server.address=0.0.0.0

# start_services.sh
#!/bin/bash
jupyter notebook --ip=0.0.0.0 --port=8888 --allow-root --NotebookApp.token='' &
streamlit run app/app.py --server.port=8501 --server.address=0.0.0.0
