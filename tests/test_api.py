
def test_app_import():
    from serve.app import app
    assert app is not None
