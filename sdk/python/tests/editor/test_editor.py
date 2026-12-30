"""The address for editors through the SDK, as the owner of a personal site
(specs/0179, SDR-5): opened on a port with a key, its key replaced, closed."""

from conftest import setting

import antinet


def test_the_owner_opens_the_address_replaces_its_key_and_closes_it():
    port = int(setting("ANET_TEST_EDITOR_PORT"))
    with antinet.connect() as owner:
        opened = owner.open_editor_address(port=port)
        assert opened["port"] == port and opened["base_url"] == f"http://127.0.0.1:{port}"
        assert len(opened["key"]) == 64
        kept = owner.open_editor_address()
        assert kept["port"] == port and "key" not in kept
        replaced = owner.open_editor_address(new_key=True)
        assert len(replaced["key"]) == 64 and replaced["key"] != opened["key"]
        assert owner.close_editor_address() is True
        assert owner.close_editor_address() is False
