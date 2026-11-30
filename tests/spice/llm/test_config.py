from __future__ import annotations

import json
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import spice.llm.config as config_module
from spice.llm.config import (
    DEFAULT_WEB_CONFIG,
    SpiceConfig,
    get_api_key,
    get_web_api_key,
    get_web_api_key_env,
    get_web_provider,
    load_config,
    load_secrets,
    save_config,
    save_secret,
)
from spice.storage.factory import create_long_task_store, create_memory_store, create_session_store
from spice.storage.sqlite_long_task import SqliteLongTaskStore
from spice.storage.sqlite_memory import SqliteMemoryHistoryBackend
from spice.storage.sqlite_sessions import SqliteSessionStore


class ConfigTests(unittest.TestCase):
    def test_load_config_reads_model_settings_from_settings_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "defaultModel": "claude-sonnet",
                        "models": {
                            "claude-sonnet": {
                                "provider": "anthropic",
                                "model": "claude-sonnet-4-5",
                                "protocol": "anthropic-messages",
                                "temperature": 0.7,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SETTINGS_PATH", settings_path):
                config = load_config()

            self.assertEqual(config.default_model, "claude-sonnet")
            self.assertEqual(config.provider, "anthropic")
            self.assertEqual(config.model, "claude-sonnet-4-5")
            self.assertEqual(config.protocol, "anthropic-messages")
            self.assertEqual(config.temperature, 0.7)
            self.assertFalse(config.memory_enabled)
            self.assertEqual(config.logging_retention_days, 7)
            self.assertEqual(config.web, DEFAULT_WEB_CONFIG)

    def test_load_config_does_not_parse_old_provider_model_selector(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "defaultModel": "deepseek/deepseek-v4-pro",
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SETTINGS_PATH", settings_path):
                config = load_config()

            self.assertEqual(config.default_model, "deepseek/deepseek-v4-pro")
            self.assertEqual(config.provider, "openai")
            self.assertEqual(config.model, "gpt-5.1")
            self.assertEqual(config.temperature, 0.2)

    def test_load_config_reads_memory_enabled_setting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            settings_path.write_text(json.dumps({"memory": {"enabled": True}}), encoding="utf-8")

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SETTINGS_PATH", settings_path):
                config = load_config()

            self.assertTrue(config.memory_enabled)

    def test_load_config_reads_memory_scope_limits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            settings_path.write_text(
                json.dumps({"memory": {"userCharLimit": 1000, "globalCharLimit": 2000, "projectCharLimit": 7000}}),
                encoding="utf-8",
            )

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SETTINGS_PATH", settings_path):
                config = load_config()

            self.assertEqual(config.memory_user_char_limit, 1000)
            self.assertEqual(config.memory_global_char_limit, 2000)
            self.assertEqual(config.memory_project_char_limit, 7000)

    def test_load_config_reads_storage_setting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            settings_path.write_text(
                json.dumps({"storage": {"backend": "sqlite", "sqlitePath": str(Path(directory) / "spice.db")}}),
                encoding="utf-8",
            )

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SETTINGS_PATH", settings_path):
                config = load_config()

            self.assertEqual(config.storage["backend"], "sqlite")
            self.assertEqual(config.storage["sqlitePath"], str(Path(directory) / "spice.db"))

    def test_load_config_normalizes_tool_and_model_routing_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "tools": {"max_concurrency": 99, "default_timeout_seconds": 0},
                        "modelRouting": {
                            "retry": {"enabled": False, "maxAttempts": 12},
                            "fallback": {"enabled": True, "profiles": ["a", "b", "c", "d"]},
                        },
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(config_module, "SETTINGS_PATH", settings_path):
                config = load_config()

            self.assertEqual(config.tools, {"max_concurrency": 16, "default_timeout_seconds": 1.0})
            self.assertFalse(config.model_routing["retry"]["enabled"])
            self.assertEqual(config.model_routing["retry"]["maxAttempts"], 5)
            self.assertEqual(config.model_routing["fallback"]["profiles"], ["a", "b", "c"])

    def test_web_defaults_are_independent_and_keep_tavily_key(self) -> None:
        config = SpiceConfig()
        self.assertEqual(get_web_provider(config), "tavily")
        self.assertEqual(get_web_api_key_env(config), "TAVILY_API_KEY")
        self.assertEqual(
            get_web_api_key_env(config, "deepseek"), "DEEPSEEK_SEARCH_API_KEY"
        )
        config.web["providers"]["tavily"]["api_key_env"] = "CUSTOM_WEB_KEY"
        self.assertEqual(SpiceConfig().web, DEFAULT_WEB_CONFIG)
        self.assertEqual(DEFAULT_WEB_CONFIG["providers"]["tavily"]["api_key_env"], "TAVILY_API_KEY")

    def test_web_settings_deep_merge_and_roundtrip(self) -> None:
        for provider in ("deepseek", "tavily"):
            with self.subTest(provider=provider), tempfile.TemporaryDirectory() as directory:
                settings_path = Path(directory) / "settings.json"
                settings_path.write_text(
                    json.dumps({"web": {
                        "provider": provider,
                        "providers": {provider: {"api_key_env": "CUSTOM_WEB_KEY"}},
                    }}),
                    encoding="utf-8",
                )
                with (
                    patch.object(config_module, "CONFIG_DIR", Path(directory)),
                    patch.object(config_module, "SETTINGS_PATH", settings_path),
                ):
                    config = load_config()
                    self.assertEqual(get_web_provider(config), provider)
                    self.assertEqual(get_web_api_key_env(config), "CUSTOM_WEB_KEY")
                    other = "tavily" if provider == "deepseek" else "deepseek"
                    self.assertEqual(
                        config.web["providers"][other], DEFAULT_WEB_CONFIG["providers"][other]
                    )
                    save_config(config)
                    self.assertEqual(load_config().web, config.web)
                payload = json.loads(settings_path.read_text(encoding="utf-8"))
                self.assertEqual(payload["web"], config.web)

    def test_save_sparse_web_settings_merges_defaults_and_omits_inline_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            config = SpiceConfig(web={
                "provider": "deepseek",
                "providers": {"deepseek": {
                    "apiKey": "inline-secret",
                    "api_key": "inline-secret",
                    "api-key": "inline-secret",
                }},
            })
            with (
                patch.object(config_module, "CONFIG_DIR", Path(directory)),
                patch.object(config_module, "SETTINGS_PATH", settings_path),
            ):
                save_config(config)
                loaded = load_config()
            expected = SpiceConfig().web
            expected["provider"] = "deepseek"
            self.assertEqual(loaded.web, expected)
            self.assertNotIn("inline-secret", settings_path.read_text(encoding="utf-8"))

    def test_invalid_web_settings_do_not_fall_back_or_save(self) -> None:
        invalid_settings = [None, [], "deepseek", False]
        invalid_settings.extend(
            {"provider": provider} for provider in ("", "brave", "DeepSeek", None, [])
        )
        invalid_settings.extend(
            {"providers": providers} for providers in (None, [], "tavily")
        )
        for provider in ("deepseek", "tavily"):
            invalid_settings.extend(
                {"providers": {provider: settings}} for settings in (None, [], "key")
            )
            invalid_settings.extend(
                {"providers": {provider: {"api_key_env": env_name}}}
                for env_name in ("", " ", "1KEY", "BAD-KEY", "KEY=VALUE", "$KEY", "KEY\n", "密钥", None, [], 12)
            )
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            with (
                patch.object(config_module, "CONFIG_DIR", Path(directory)),
                patch.object(config_module, "SETTINGS_PATH", settings_path),
            ):
                for web in invalid_settings:
                    with self.subTest(web=web):
                        original = json.dumps({"web": web})
                        settings_path.write_text(original, encoding="utf-8")
                        config = load_config()
                        for accessor in (get_web_provider, get_web_api_key_env, get_web_api_key):
                            with self.assertRaises(ValueError):
                                accessor(config)
                        with self.assertRaises(ValueError):
                            save_config(config)
                        self.assertEqual(settings_path.read_text(encoding="utf-8"), original)

    def test_web_env_rejects_invalid_explicit_provider(self) -> None:
        for provider in ("", "brave", "DeepSeek", [], 12):
            with self.subTest(provider=provider), self.assertRaises(ValueError):
                get_web_api_key_env(SpiceConfig(), provider)

    def test_web_keys_are_isolated_from_chat_and_other_backend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            secrets_path = Path(directory) / "secrets.json"
            with (
                patch.object(config_module, "SECRETS_PATH", secrets_path),
                patch.dict("os.environ", {}, clear=True),
            ):
                for provider in ("deepseek", "tavily"):
                    with self.subTest(provider=provider):
                        config = SpiceConfig(provider="deepseek")
                        config.web["provider"] = provider
                        env_name = get_web_api_key_env(config)
                        other = "tavily" if provider == "deepseek" else "deepseek"
                        unrelated = {
                            "DEEPSEEK_API_KEY": "chat-key",
                            "OPENAI_API_KEY": "other-chat-key",
                            "deepseek": "legacy-chat-key",
                            "tavily": "legacy-web-key",
                            get_web_api_key_env(config, other): "other-backend-key",
                        }
                        secrets_path.write_text(json.dumps(unrelated), encoding="utf-8")
                        with patch.dict("os.environ", unrelated):
                            self.assertIsNone(get_web_api_key(config))
                            secrets_path.write_text(
                                json.dumps({**unrelated, env_name: "web-secret"}), encoding="utf-8"
                            )
                            self.assertEqual(get_web_api_key(config), "web-secret")
                            with patch.dict("os.environ", {env_name: "web-env"}):
                                self.assertEqual(get_web_api_key(config), "web-env")

    def test_custom_web_env_uses_only_exact_environment_and_secret_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            secrets_path = Path(directory) / "secrets.json"
            with (
                patch.object(config_module, "CONFIG_DIR", Path(directory)),
                patch.object(config_module, "SECRETS_PATH", secrets_path),
                patch.dict("os.environ", {}, clear=True),
            ):
                for provider in ("deepseek", "tavily"):
                    for env_name in ("CUSTOM_WEB_KEY", "_web_key2", "deepseek"):
                        with self.subTest(provider=provider, env_name=env_name):
                            config = SpiceConfig()
                            config.web["provider"] = provider
                            config.web["providers"][provider]["api_key_env"] = env_name
                            defaults = {
                                "DEEPSEEK_API_KEY": "chat-key",
                                "DEEPSEEK_SEARCH_API_KEY": "default-search-key",
                                "TAVILY_API_KEY": "default-tavily-key",
                            }
                            secrets_path.write_text(json.dumps(defaults), encoding="utf-8")
                            with patch.dict("os.environ", defaults):
                                self.assertEqual(get_web_api_key_env(config), env_name)
                                self.assertIsNone(get_web_api_key(config))
                                save_secret(provider, "custom-secret", env_name=env_name)
                                self.assertEqual(get_web_api_key(config), "custom-secret")
                                self.assertEqual(load_secrets()[env_name], "custom-secret")
                                self.assertEqual(load_secrets()["DEEPSEEK_API_KEY"], "chat-key")
                                with patch.dict("os.environ", {env_name: "custom-env"}):
                                    self.assertEqual(get_web_api_key(config), "custom-env")

    def test_load_config_rejects_unknown_storage_backend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            settings_path.write_text(json.dumps({"storage": {"backend": "postgres"}}), encoding="utf-8")

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SETTINGS_PATH", settings_path):
                config = load_config()

            self.assertEqual(config.storage["backend"], "file")

    def test_create_session_store_uses_sqlite_backend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = SpiceConfig(storage={"backend": "sqlite", "sqlitePath": str(Path(directory) / "spice.db")})

            store = create_session_store(config, cwd=Path(directory))

            self.assertIsInstance(store, SqliteSessionStore)

    def test_create_application_stores_use_sqlite_backend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = SpiceConfig(storage={"backend": "sqlite", "sqlitePath": str(Path(directory) / "spice.db")})

            task_store = create_long_task_store(config)
            memory_store = create_memory_store(config)

            self.assertIsInstance(task_store, SqliteLongTaskStore)
            self.assertIsInstance(memory_store.history_backend, SqliteMemoryHistoryBackend)

    def test_load_config_reads_logging_retention_days_setting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            settings_path.write_text(json.dumps({"logging": {"retention_days": 14}}), encoding="utf-8")

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SETTINGS_PATH", settings_path):
                config = load_config()

            self.assertEqual(config.logging_retention_days, 14)

    def test_save_config_writes_models_profiles_and_no_api_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "models": {
                            "local-qwen": {
                                "provider": "local-openai",
                                "model": "qwen-coder",
                                "baseUrl": "http://localhost:1234/v1",
                                "protocol": "openai-completions",
                                "context_window": 64000,
                                "output_tokens": 4096,
                                "apiKey": "should-not-persist",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SETTINGS_PATH", settings_path):
                save_config(
                    SpiceConfig(
                        default_model="local-qwen",
                        provider="local-openai",
                        model="qwen-coder",
                        temperature=0.1,
                        protocol="openai-completions",
                        base_url="http://localhost:1234/v1",
                        model_profiles={
                            "local-qwen": {
                                "provider": "local-openai",
                                "model": "qwen-coder",
                                "baseUrl": "http://localhost:1234/v1",
                                "protocol": "openai-completions",
                                "context_window": 64000,
                                "output_tokens": 4096,
                                "apiKey": "should-not-persist",
                                "temperature": 0.1,
                            }
                        },
                        memory_enabled=True,
                        logging_retention_days=14,
                    )
                )

            data = json.loads(settings_path.read_text(encoding="utf-8"))
            self.assertEqual(data["defaultModel"], "local-qwen")
            self.assertNotIn("debug", data)
            self.assertEqual(
                data["memory"],
                {"enabled": True, "userCharLimit": 1500, "globalCharLimit": 3000, "projectCharLimit": 3000},
            )
            self.assertEqual(data["logging"], {"retention_days": 14})
            self.assertNotIn("model", data)
            self.assertNotIn("providers", data)
            self.assertEqual(
                data["models"]["local-qwen"],
                {
                    "provider": "local-openai",
                    "model": "qwen-coder",
                    "baseUrl": "http://localhost:1234/v1",
                    "protocol": "openai-completions",
                    "context_window": 64000,
                    "output_tokens": 4096,
                    "temperature": 0.1,
                },
            )

    def test_save_config_preserves_settings_owned_by_other_subsystems(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "mcpServers": {"filesystem": {"command": "server"}},
                        "providers": {"local": {"baseUrl": "http://localhost:1234/v1"}},
                        "extensionSetting": {"enabled": True},
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SETTINGS_PATH", settings_path):
                save_config(SpiceConfig(memory_enabled=True))

            data = json.loads(settings_path.read_text(encoding="utf-8"))
            self.assertEqual(data["mcpServers"], {"filesystem": {"command": "server"}})
            self.assertEqual(data["providers"], {"local": {"baseUrl": "http://localhost:1234/v1"}})
            self.assertEqual(data["extensionSetting"], {"enabled": True})
            self.assertTrue(data["memory"]["enabled"])

    def test_get_api_key_reads_secret_by_env_name_before_provider_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            secrets_path = Path(directory) / "secrets.json"
            secrets_path.write_text(json.dumps({"DEEPSEEK_API_KEY": "from-secret", "deepseek": "from-provider"}), encoding="utf-8")

            with (
                patch.object(config_module, "CONFIG_DIR", Path(directory)),
                patch.object(config_module, "SECRETS_PATH", secrets_path),
                patch.dict("os.environ", {}, clear=True),
            ):
                api_key = get_api_key("deepseek", env_names=["DEEPSEEK_API_KEY"])

            self.assertEqual(api_key, "from-secret")

    def test_save_secret_uses_default_env_name_for_builtin_provider(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            secrets_path = Path(directory) / "secrets.json"

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SECRETS_PATH", secrets_path):
                save_secret("deepseek", "secret-value")

            data = json.loads(secrets_path.read_text(encoding="utf-8"))
            self.assertEqual(data, {"DEEPSEEK_API_KEY": "secret-value"})

    def test_save_secret_restricts_file_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            secrets_path = Path(directory) / "secrets.json"

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SECRETS_PATH", secrets_path):
                save_secret("deepseek", "secret-value")

            mode = stat.S_IMODE(secrets_path.stat().st_mode)
            self.assertEqual(mode, 0o600)

    def test_load_config_warns_for_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.json"
            settings_path.write_text("{invalid", encoding="utf-8")

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SETTINGS_PATH", settings_path):
                with self.assertLogs("spice.llm.config", level="WARNING") as logs:
                    loaded = load_config()

            self.assertEqual(loaded.provider, SpiceConfig.provider)
            self.assertIn("config_json_invalid", "\n".join(logs.output))

    def test_load_secrets_repairs_file_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            secrets_path = Path(directory) / "secrets.json"
            secrets_path.write_text(json.dumps({"OPENAI_API_KEY": "secret"}), encoding="utf-8")
            secrets_path.chmod(0o644)

            with patch.object(config_module, "CONFIG_DIR", Path(directory)), patch.object(config_module, "SECRETS_PATH", secrets_path):
                with self.assertLogs("spice.llm.config", level="WARNING") as logs:
                    secrets = load_secrets()

            self.assertEqual(secrets["OPENAI_API_KEY"], "secret")
            self.assertEqual(stat.S_IMODE(secrets_path.stat().st_mode), 0o600)
            self.assertIn("secrets_permissions_restricted", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
