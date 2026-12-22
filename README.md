# Election GNN

A Heterogeneous Graph Neural Network (GNN) built with PyTorch Geometric to model and predict election outcomes (`vote_share`) across `politician`, `district`, and `donor` entities.

## Architecture

- **Model:** 2-layer `SAGEConv` converted to a heterogeneous graph via `to_hetero`
- **Hidden Space:** All node types (`politician`, `district`, `donor`) are projected to a shared 8-channel hidden representation, enabling 2-hop message passing across the graph.
- **Task:** Node regression (predicting politician `vote_share`) using MSE loss and a 70/30 train/test split (`train_mask` / `test_mask`).

## Project Structure

```text
.
├── train_gnn.py          # Heterogeneous 2-layer SAGEConv training & evaluation loop
├── connector.py          # Neo4j database connector
├── etl_load.py           # ETL pipeline for loading data
├── load_real_data.py     # Script to fetch/process real election & census data
├── test_census.py        # Census API test script
├── test_fec.py           # FEC API test script
└── data/                 # Election, district, donor, funding, politician & results CSVs
