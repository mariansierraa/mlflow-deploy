.PHONY: install train validate

install:
	pip install --upgrade pip && \
	pip install -r requirements.txt

train:
	python train.py

validate:
	python validate.py