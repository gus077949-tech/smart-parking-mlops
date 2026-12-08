PYTHON = venv/bin/python
PIP = venv/bin/pip
DVC = venv/bin/dvc

.PHONY: install data train mlflow-ui clean

install:
	python3 -m venv venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

data:
	$(PYTHON) src/data/download_data.py
	$(DVC) add data/raw
	@echo "Данные скачаны и добавлены в DVC. Не забудьте закоммитить data/raw.dvc!"

train:
	@if [ ! -f "data/raw/data.yaml" ]; then $(MAKE) data; fi
	$(PYTHON) src/models/train.py

mlflow-ui:
	venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

clean:
	rm -rf runs/ mlruns/ mlflow.db
