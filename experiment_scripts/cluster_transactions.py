"""Compatibility entry point; implementation is consolidated in cluster_association.py."""
from cluster_association import *  # noqa: F401,F403
from feature_engineering import make_cluster_features as make_features

make_preprocessor = cluster_preprocessor

if __name__ == "__main__":
    clustering_main()
