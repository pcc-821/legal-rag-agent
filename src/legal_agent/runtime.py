from contextlib import ExitStack, contextmanager
import logging

import httpx
from langgraph.checkpoint.postgres import PostgresSaver
from neo4j import GraphDatabase
from psycopg import Error as DatabaseError
from psycopg_pool import ConnectionPool, PoolTimeout

from .config import Settings
from .contract_graph import ContractGraph
from .models import Models
from .retrieval import Retrieval
from .store import Store
from .workflow import Consultation

logger = logging.getLogger(__name__)


def graph_client(stack: ExitStack, config: Settings, *, write: bool = False):
    user = config.neo4j_write_user if write else config.neo4j_read_user
    password = config.neo4j_write_password if write else config.neo4j_read_password
    if not user or not password.get_secret_value():
        return None
    driver = stack.enter_context(GraphDatabase.driver(
        config.neo4j_uri, auth=(user, password.get_secret_value()), connection_timeout=2,
        connection_acquisition_timeout=3, max_transaction_retry_time=2,
    ))
    return ContractGraph(driver, config.neo4j_database, config.graph_timeout)


@contextmanager
def core(config: Settings, *, runtime=False):
    with ExitStack() as stack:
        pool = stack.enter_context(ConnectionPool(
            config.knowledge_dsn.get_secret_value(), min_size=0, max_size=12, timeout=5,
            check=ConnectionPool.check_connection,
            kwargs={'connect_timeout': 3, 'prepare_threshold': None, 'options': '-c statement_timeout=8000'},
        ))
        http = stack.enter_context(httpx.Client(
            follow_redirects=False,
            trust_env=False,
            limits=httpx.Limits(max_connections=40, max_keepalive_connections=20),
        ))
        local_http = stack.enter_context(httpx.Client(follow_redirects=False, trust_env=False))
        store = Store(pool)
        models = Models(config, http, local_http)
        graph = graph_client(stack, config) if runtime else None
        yield store, models, graph


@contextmanager
def checkpoints(config: Settings):
    with ConnectionPool(
        config.checkpoint_dsn.get_secret_value(), min_size=0, max_size=12, timeout=5,
        check=ConnectionPool.check_connection,
        kwargs={'autocommit': True, 'prepare_threshold': None, 'connect_timeout': 3},
    ) as pool:
        yield PostgresSaver(pool)


@contextmanager
def services(config: Settings):
    with core(config, runtime=True) as (store, models, graph_db), checkpoints(config) as saver:
        retrieval = Retrieval(store, models, graph_db)
        try:
            retrieval.preload_public_index()
        except (DatabaseError, PoolTimeout, OSError) as error:
            logger.warning('启动时未加载公开 BM25 索引 (%s)', type(error).__name__)
        pipeline = Consultation(models, retrieval)
        yield store, pipeline.build(saver), retrieval
