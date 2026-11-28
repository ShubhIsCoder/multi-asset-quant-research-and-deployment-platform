.RECIPEPREFIX = >
.PHONY: up down ps logs produce bronze test lint fmt clean

up:            ## start the whole local stack
> @test -f .env || cp .env.example .env
> docker compose up -d --build
> @echo "Redpanda console :8080 | MinIO :9001 | MLflow :5000 | Airflow :8082 (admin/admin) | Spark UI :4040"

down:
> docker compose down

ps:
> docker compose ps

logs:
> docker compose logs -f --tail=100

produce:       ## stream Binance trades into Kafka (Ctrl-C to stop)
> docker compose exec spark python -m ingestion.binance_producer

bronze:        ## Kafka -> Delta bronze streaming job
> docker compose exec spark python -m pipelines.bronze_trades

test:
> pytest -q

lint:
> ruff check .

fmt:
> ruff check --fix . && ruff format .

clean:         ## destroys all local data volumes
> docker compose down -v
