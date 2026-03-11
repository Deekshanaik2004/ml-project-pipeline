pipeline {
    agent any

    stages {

        stage('Install Dependencies') {
            steps {
                bat 'pip install -r requirements.txt'
            }
        }

        stage('Train Model') {
            steps {
                bat 'python src/train_model.py'
            }
        }

        stage('Evaluate Model') {
            steps {
                bat 'python src/evaluate.py'
            }
        }

    }
}