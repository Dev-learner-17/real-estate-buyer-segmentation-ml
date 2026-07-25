install:
	pip install -r requirements/dev.txt -r requirements/dashboard.txt

train:
	python scripts/train.py

dashboard:
	streamlit run dashboard/app.py

test:
	pytest tests/

lint:
	ruff check .
	black --check .

clean:
	rm -rf __pycache__ .pytest_cache src/__pycache__ dashboard/__pycache__
