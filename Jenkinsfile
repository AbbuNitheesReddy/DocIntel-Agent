pipeline {
    agent any

    stages {
        stage('Install') {
            steps {
                sh 'pip install -r requirements.txt'
            }
        }

        stage('Test') {
            steps {
                sh 'LLM_API_KEY=ollama LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3:14b pytest -q'
            }
        }

        stage('Docker Build') {
            steps {
                sh 'docker build -t docintel-agent .'
            }
        }
    }
}
