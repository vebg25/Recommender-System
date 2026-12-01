python3 -m venv .venv
source .venv/bin/activate

pip install numpy pandas scipy scikit-learn matplotlib seaborn jupyter ipykernel pytest

mkdir -p data/{raw,processed}
mkdir -p notebooks
mkdir -p src/{data,evaluation,retrieval,ranking,reranking,serving}
mkdir -p tests artifacts experiments articles

pip freeze > requirements.txt

curl -L https://files.grouplens.org/datasets/movielens/ml-100k.zip \
    -o data/raw/ml-100k.zip

unzip data/raw/ml-100k.zip -d data/raw/