import mlflow
import os
from typing import Dict, Any, Optional
import uuid
import time
import threading
from datetime import datetime

class MLflowTracker:
    def __init__(self, tracking_uri: str = "http://127.0.0.1:5000/", experiment_name: str = "agent_supervisor", 
                 auto_offline: bool = True, connection_timeout: int = 3):
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.connection_timeout = connection_timeout
        self.auto_offline = auto_offline
        self.mlflow_available = True
        self.offline_mode = False
        self.session_id = str(uuid.uuid4())
        self.runs = {}
        self.offline_runs = {}
        self.global_params = {}
        self.offline_data = []
        self._initialize_mlflow()

    def _initialize_mlflow(self):
        try:
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            try:
                client = mlflow.tracking.MlflowClient()
                experiment = client.get_experiment_by_name(self.experiment_name)
                if experiment:
                    client.set_experiment_tag(experiment.experiment_id, "mlflow.experimentType", "LLM")
            except Exception:
                pass
            if self.auto_offline:
                self._check_connection()
        except Exception as e:
            print(f"MLflow初始化失败: {e}")
            self._enable_offline_mode()

    def _check_connection(self) -> bool:
        def check_in_thread():
            try:
                experiment = mlflow.get_experiment_by_name(self.experiment_name)
                if experiment:
                    self.mlflow_available = True
                    self.offline_mode = False
                    print(f"MLflow连接正常 (跟踪URI: {self.tracking_uri})")
                else:
                    self._enable_offline_mode()
            except Exception:
                self._enable_offline_mode()
        if self.connection_timeout <= 0:
            try:
                check_in_thread()
            except:
                self._enable_offline_mode()
        else:
            thread = threading.Thread(target=check_in_thread)
            thread.daemon = True
            thread.start()
            thread.join(timeout=self.connection_timeout)
            if thread.is_alive():
                print(f"MLflow连接超时({self.connection_timeout}秒)，启用离线模式")
                self._enable_offline_mode()

    def _enable_offline_mode(self):
        self.mlflow_available = False
        self.offline_mode = True
        print(f" 已切换到离线模式 - MLflow跟踪功能暂时禁用")

    def _log_offline(self, agent_type: str, action: str, data: Any):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = {
            "timestamp": timestamp,
            "agent_type": agent_type,
            "action": action,
            "data": data,
            "session_id": self.session_id
        }
        self.offline_data.append(log_entry)
        if isinstance(data, dict):
            data_preview = {k: (str(v)[:50] + "..." if len(str(v)) > 50 else v) 
                           for k, v in data.items()}
        else:
            data_preview = str(data)[:100] + ("..." if len(str(data)) > 100 else "")
        print(f"[{timestamp}] 离线模式 - {agent_type}: {action} - {data_preview}")

    def set_global_params(self, params: Dict[str, Any]):
        if not self.offline_mode:
            self.global_params.update(params)
        else:
            self._log_offline("global", "set_global_params", params)
            self.global_params.update(params)

    def start_run(self, agent_type: str, run_name: Optional[str] = None, nested: bool = True) -> str:
        if run_name is None:
            run_name = f"{agent_type}_{self.session_id[:8]}_{int(time.time())}"
        if self.offline_mode:
            run_id = f"offline_run_{agent_type}_{int(time.time())}"
            self.offline_runs[agent_type] = {
                'run_id': run_id,
                'run_name': run_name,
                'agent_type': agent_type,
                'start_time': time.time()
            }
            self._log_offline(agent_type, "start_run", {
                'run_name': run_name,
                'nested': nested
            })
            return run_id
        else:
            try:
                run = mlflow.start_run(run_name=run_name, nested=nested, tags={"agent_type": agent_type, "session_id": self.session_id})
                run_id = run.info.run_id
                self.runs[agent_type] = run
                for param_name, param_value in self.global_params.items():
                    mlflow.log_param(param_name, param_value)
                mlflow.set_tag("agent_type", agent_type)
                mlflow.set_tag("session_id", self.session_id)
                return run_id
            except Exception as e:
                print(f"无法开始MLflow运行: {e}，切换到离线模式")
                self._enable_offline_mode()
                return self.start_run(agent_type, run_name, nested)

    def log_params(self, agent_type: str, params: Dict[str, Any]):
        if self.offline_mode:
            self._log_offline(agent_type, "log_params", params)
            return
        if agent_type in self.runs and self.runs[agent_type].info.run_id:
            try:
                prefixed_params = {}
                timestamp = str(int(time.time() * 1000000))[-6:]
                for key, value in params.items():
                    safe_key = f"{agent_type}_{key}_{timestamp}"
                    if isinstance(value, str):
                        safe_value = value.encode('utf-8', errors='replace').decode('utf-8')
                    else:
                        safe_value = str(value) if value is not None else ""
                    prefixed_params[safe_key] = safe_value
                mlflow.log_params(prefixed_params)
            except Exception as e:
                print(f"记录参数时出错: {e}，切换到离线模式")
                self._enable_offline_mode()
                self._log_offline(agent_type, "log_params", params)
                pass

    def log_metrics(self, agent_type: str, metrics: Dict[str, float], step: Optional[int] = None):
        if self.offline_mode:
            self._log_offline(agent_type, "log_metrics", metrics)
            return
        if agent_type in self.runs and self.runs[agent_type].info.run_id:
            try:
                mlflow.log_metrics(metrics, step=step)
            except Exception as e:
                print(f"记录指标时出错: {e}，切换到离线模式")
                self._enable_offline_mode()
                self._log_offline(agent_type, "log_metrics", metrics)
                pass

    def log_artifact(self, agent_type: str, local_path: str, artifact_path: Optional[str] = None):
        if self.offline_mode:
            self._log_offline(agent_type, "log_artifact", {
                'local_path': local_path,
                'artifact_path': artifact_path
            })
            return
        if agent_type in self.runs and self.runs[agent_type].info.run_id:
            try:
                mlflow.log_artifact(local_path, artifact_path)
            except Exception as e:
                print(f"记录制品时出错: {e}，切换到离线模式")
                self._enable_offline_mode()
                self._log_offline(agent_type, "log_artifact", {
                    'local_path': local_path,
                    'artifact_path': artifact_path
                })
                pass

    def log_text(self, agent_type: str, text: str, artifact_file: str):
        if self.offline_mode:
            self._log_offline(agent_type, "log_text", {
                'artifact_file': artifact_file,
                'text_length': len(str(text))
            })
            return
        if agent_type in self.runs and self.runs[agent_type].info.run_id:
            try:
                safe_text = str(text) if text is not None else ""
                safe_text = safe_text.encode('utf-8', errors='replace').decode('utf-8')
                mlflow.log_text(safe_text, artifact_file)
            except Exception as e:
                print(f"记录文本时出错: {e}，切换到离线模式")
                self._enable_offline_mode()
                self._log_offline(agent_type, "log_text", {
                    'artifact_file': artifact_file,
                    'text_length': len(safe_text)
                })
                pass

    def log_query_and_response(self, agent_type: str, query: str, response: str, processing_time: Optional[float] = None):
        if self.offline_mode:
            log_data = {
                'query': str(query)[:100] + ("..." if len(str(query)) > 100 else ""),
                'response': str(response)[:200] + ("..." if len(str(response)) > 200 else ""),
                'processing_time': processing_time
            }
            self._log_offline(agent_type, "log_query_and_response", log_data)
            return
        if agent_type in self.runs and self.runs[agent_type].info.run_id:
            try:
                safe_query = str(query) if query is not None else ""
                safe_query = safe_query.encode('utf-8', errors='replace').decode('utf-8')
                safe_response = str(response) if response is not None else ""
                safe_response = safe_response.encode('utf-8', errors='replace').decode('utf-8')
                query_param_key = f"{agent_type}_query"
                response_param_key = f"{agent_type}_response"
                mlflow.log_param(query_param_key, safe_query)
                max_response_length = 2000
                if len(safe_response) > max_response_length:
                    truncated_response = safe_response[:max_response_length] + "... (truncated)"
                else:
                    truncated_response = safe_response
                mlflow.log_param(response_param_key, truncated_response)
                mlflow.log_text(f"Query: {safe_query}\n\nResponse: {safe_response}", f"{agent_type}_query_response.txt")
                metrics = {}
                if processing_time is not None:
                    metrics["processing_time"] = processing_time
                metrics["query_length"] = len(safe_query)
                metrics["response_length"] = len(safe_response)
                mlflow.log_metrics(metrics)
            except Exception as e:
                print(f"记录查询和响应时出错: {e}，切换到离线模式")
                self._enable_offline_mode()
                self._log_offline(agent_type, "log_query_and_response", {
                    'query': str(query),
                    'response': str(response)[:200] + "...",
                    'processing_time': processing_time
                })
                pass

    def log_metric(self, agent_type: str, name: str, value: float, step: Optional[int] = None):
        self.log_metrics(agent_type, {name: value}, step)

    def end_run(self, agent_type: str, status: str = "FINISHED"):
        try:
            if agent_type in self.runs and self.runs[agent_type].info.run_id:
                mlflow.end_run(status)
                del self.runs[agent_type]
        except Exception as e:
            print(f"结束运行时出错: {e}")
            pass

    def end_all_runs(self, status: str = "FINISHED"):
        for agent_type in list(self.runs.keys()):
            self.end_run(agent_type, status)

tracker = MLflowTracker()