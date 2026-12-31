CREATE TABLE IF NOT EXISTS runs (
  id INT AUTO_INCREMENT PRIMARY KEY,
  run_type VARCHAR(32) NOT NULL,          -- 'amr_bench' | 'rl_domain_rand'
  note VARCHAR(255) DEFAULT '',
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS amr_benchmarks (
  id INT AUTO_INCREMENT PRIMARY KEY,
  run_id INT NOT NULL,
  param VARCHAR(32) NOT NULL,
  value DOUBLE NOT NULL,
  distance_m DOUBLE NOT NULL,
  final_z_m DOUBLE NOT NULL,
  FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS rl_episodes (
  id INT AUTO_INCREMENT PRIMARY KEY,
  run_id INT NOT NULL,
  episode INT NOT NULL,
  friction DOUBLE NOT NULL,
  slope_deg DOUBLE NOT NULL,
  payload_kg DOUBLE NOT NULL,
  cargo_friction DOUBLE NOT NULL,
  steps INT NOT NULL,
  dist_m DOUBLE NOT NULL,
  reward DOUBLE NOT NULL,
  reason VARCHAR(32) NOT NULL,            -- 'reached' | 'cargo_dropped' | 'timeout'
  success TINYINT(1) NOT NULL,
  INDEX idx_rl_reason (reason),
  INDEX idx_rl_slope (slope_deg),
  FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);
