# # Use lightweight Python image
# FROM python:3.10-slim

# WORKDIR /app

# COPY requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt

# COPY . .

# EXPOSE 8501
# EXPOSE 8888

# # Use the entrypoint script to launch both services
# CMD ["./start_services.sh"]

# Use a lightweight Python image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . .

# Expose ports for Streamlit and Jupyter
EXPOSE 8501 8888

# Default command: start both Streamlit and Jupyter
CMD ["bash", "start_services.sh"]


