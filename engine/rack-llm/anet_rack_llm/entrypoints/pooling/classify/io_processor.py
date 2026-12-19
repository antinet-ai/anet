from ..base.io_processor import PoolingIOProcessor


class ClassifyIOProcessor(PoolingIOProcessor):
    name = "classify"


class TokenClassifyIOProcessor(PoolingIOProcessor):
    name = "token_classify"
