"""
Custom callbacks for training monitoring.

Provides rich progress display with key metrics for long training runs.
"""

from stable_baselines3.common.callbacks import BaseCallback
import time
from typing import Optional

# Try to import rich, fall back to simple progress if not available
try:
    from rich.progress import Progress, TextColumn, BarColumn, TaskProgressColumn, TimeRemainingColumn, SpinnerColumn
    from rich.console import Console
    from rich.table import Table
    from rich.live import Live
    from rich.panel import Panel
    from rich.layout import Layout
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


class RichProgressCallback(BaseCallback):
    """
    Rich progress bar callback for SB3 training.
    
    Shows a live-updating display with:
    - Progress bar with percentage and ETA
    - Episode reward (mean)
    - Success rate (if available)
    - FPS
    
    Falls back to simple text progress if rich is not available.
    
    Usage:
        callback = RichProgressCallback(total_timesteps=500000)
        model.learn(total_timesteps=500000, callback=callback, progress_bar=False)
    """
    
    def __init__(
        self, 
        total_timesteps: int,
        update_freq: int = 1000,
        verbose: int = 0,
        already_completed: int = 0,
    ):
        """
        Args:
            total_timesteps: Total training timesteps for THIS session
            update_freq: How often to update display (in timesteps)
            verbose: Verbosity level (0 = minimal, 1 = detailed)
            already_completed: Steps already completed before this session (for resume)
        """
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.already_completed = already_completed
        self.overall_target = total_timesteps + already_completed
        self.update_freq = update_freq
        self.progress = None
        self.task = None
        self.live = None
        self.start_time = None
        self.last_update = 0
        self.use_rich = RICH_AVAILABLE
        
        # Metrics tracking
        self.ep_rew_mean = 0.0
        self.ep_len_mean = 0.0
        self.success_rate = 0.0
        self.fps = 0.0
        
    def _on_training_start(self) -> None:
        """Initialize progress bar at training start."""
        self.start_time = time.time()
        # Record the starting timestep count so FPS only measures THIS session.
        # On resume (reset_num_timesteps=False), num_timesteps starts at the
        # checkpoint value, not 0.
        self._start_timesteps = self.num_timesteps
        
        if self.use_rich:
            try:
                # Create rich progress with custom columns
                self.progress = Progress(
                    SpinnerColumn(),
                    TextColumn("[bold blue]{task.description}"),
                    BarColumn(bar_width=40),
                    TaskProgressColumn(),
                    TextColumn("•"),
                    TimeRemainingColumn(),
                    TextColumn("•"),
                    TextColumn("[green]FPS: {task.fields[fps]:,.0f}"),
                    TextColumn("•"),
                    TextColumn("[yellow]Reward: {task.fields[reward]:.2f}"),
                    TextColumn("•"),
                    TextColumn("[cyan]Win: {task.fields[success]:.1%}"),
                    refresh_per_second=4,
                    transient=False,  # Keep progress bar visible
                )
                
                self.task = self.progress.add_task(
                    "Training",
                    total=self.overall_target,
                    completed=self.already_completed,  # Start at resumed position
                    fps=0,
                    reward=0.0,
                    success=0.0,
                )
                
                # Use Live context for in-place updates
                self.live = Live(self.progress, console=Console(force_terminal=True), refresh_per_second=4)
                self.live.start()
            except Exception as e:
                print(f"Warning: Could not initialize rich progress bar ({e}), using text progress")
                self.use_rich = False
                self._print_text_header()
        else:
            self._print_text_header()
    
    def _print_text_header(self):
        """Print simple text header."""
        print(f"\n{'='*70}")
        print(f"Training: {self.total_timesteps:,} timesteps")
        print(f"{'='*70}")
    
    def _on_step(self) -> bool:
        """Update progress on each step."""
        current_timesteps = self.num_timesteps
        # Session-relative progress (0 → total_timesteps, not checkpoint → target)
        session_steps = current_timesteps - self._start_timesteps
        
        # Update at specified frequency
        if session_steps - self.last_update >= self.update_freq:
            self.last_update = session_steps
            
            # Get metrics
            self._update_metrics()
            
            # Calculate FPS (session-relative, not global)
            elapsed = time.time() - self.start_time
            self.fps = session_steps / elapsed if elapsed > 0 else 0
            
            if self.use_rich and self.progress is not None:
                try:
                    self.progress.update(
                        self.task,
                        completed=self.already_completed + session_steps,  # Overall progress
                        fps=self.fps,
                        reward=self.ep_rew_mean,
                        success=self.success_rate,
                    )
                except Exception:
                    # Fall back to text if rich fails
                    self.use_rich = False
                    self._print_text_progress(session_steps)
            else:
                self._print_text_progress(session_steps)
        
        return True
    
    def _update_metrics(self):
        """Update metrics from model's episode buffer."""
        if hasattr(self.model, 'ep_info_buffer') and len(self.model.ep_info_buffer) > 0:
            ep_rewards = [ep['r'] for ep in self.model.ep_info_buffer]
            ep_lengths = [ep['l'] for ep in self.model.ep_info_buffer]
            if ep_rewards:
                self.ep_rew_mean = sum(ep_rewards) / len(ep_rewards)
                self.ep_len_mean = sum(ep_lengths) / len(ep_lengths)
            
            # Success rate — SB3 stores is_success in ep_success_buffer, not ep_info_buffer
            if hasattr(self.model, 'ep_success_buffer') and len(self.model.ep_success_buffer) > 0:
                self.success_rate = sum(self.model.ep_success_buffer) / len(self.model.ep_success_buffer)
    
    def _print_text_progress(self, session_steps: int):
        """Print text-based progress update."""
        elapsed = time.time() - self.start_time
        overall_steps = self.already_completed + session_steps
        progress_pct = min(overall_steps / self.overall_target * 100, 100.0)  # Cap at 100%
        eta_seconds = max((self.total_timesteps - session_steps) / self.fps, 0) if self.fps > 0 else 0
        eta_min = eta_seconds / 60
        
        print(f"[{progress_pct:5.1f}%] {overall_steps:>8,}/{self.overall_target:,} | "
              f"FPS: {self.fps:,.0f} | Reward: {self.ep_rew_mean:+.2f} | "
              f"Win: {self.success_rate:.1%} | ETA: {eta_min:.0f}m")
    
    def _on_training_end(self) -> None:
        """Clean up progress bar."""
        elapsed = time.time() - self.start_time
        session_steps = self.num_timesteps - self._start_timesteps
        avg_fps = session_steps / elapsed if elapsed > 0 else 0

        if self.use_rich and self.live is not None:
            try:
                self.progress.update(self.task, completed=self.overall_target)
                self.live.stop()
                
                # Print final summary with rich table
                console = Console()
                table = Table(title="Training Complete", show_header=True, header_style="bold magenta")
                table.add_column("Metric", style="cyan")
                table.add_column("Value", style="green")
                
                table.add_row("Total Timesteps", f"{self.num_timesteps:,}")
                table.add_row("Duration", f"{elapsed/60:.1f} min")
                table.add_row("Average FPS", f"{avg_fps:.1f}")
                table.add_row("Final Reward (mean)", f"{self.ep_rew_mean:.2f}")
                table.add_row("Final Success Rate", f"{self.success_rate:.1%}")
                
                console.print(table)
            except Exception:
                self._print_text_summary(elapsed)
        else:
            self._print_text_summary(elapsed)
    
    def _print_text_summary(self, elapsed: float):
        """Print text-based training summary."""
        session_steps = self.num_timesteps - self._start_timesteps
        avg_fps = session_steps / elapsed if elapsed > 0 else 0
        print(f"\n{'='*70}")
        print(f"Training Complete!")
        print(f"  Timesteps: {self.num_timesteps:,}")
        print(f"  Duration:  {elapsed/60:.1f} min")
        print(f"  Avg FPS:   {avg_fps:.1f}")
        print(f"  Reward:    {self.ep_rew_mean:.2f}")
        print(f"  Win Rate:  {self.success_rate:.1%}")
        print(f"{'='*70}\n")


class ProgressCallback(BaseCallback):
    """
    Simple text-based progress callback (no rich dependency).
    
    Prints periodic updates with key metrics.
    """
    
    def __init__(
        self,
        total_timesteps: int,
        update_freq: int = 10000,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.update_freq = update_freq
        self.start_time = None
        self.last_update = 0
        
    def _on_training_start(self) -> None:
        self.start_time = time.time()
        print(f"\n{'='*60}")
        print(f"Training started: {self.total_timesteps:,} timesteps")
        print(f"{'='*60}\n")
        
    def _on_step(self) -> bool:
        current = self.num_timesteps
        
        if current - self.last_update >= self.update_freq:
            self.last_update = current
            
            elapsed = time.time() - self.start_time
            fps = current / elapsed if elapsed > 0 else 0
            progress = current / self.total_timesteps * 100
            eta_seconds = (self.total_timesteps - current) / fps if fps > 0 else 0
            eta_min = eta_seconds / 60
            
            # Get episode reward if available
            ep_rew = 0.0
            success = 0.0
            if hasattr(self.model, 'ep_info_buffer') and len(self.model.ep_info_buffer) > 0:
                ep_rewards = [ep['r'] for ep in self.model.ep_info_buffer]
                if ep_rewards:
                    ep_rew = sum(ep_rewards) / len(ep_rewards)
            if hasattr(self.model, 'ep_success_buffer') and len(self.model.ep_success_buffer) > 0:
                success = sum(self.model.ep_success_buffer) / len(self.model.ep_success_buffer)
            
            print(f"[{progress:5.1f}%] {current:>8,}/{self.total_timesteps:,} steps | "
                  f"FPS: {fps:,.0f} | Reward: {ep_rew:+.2f} | Win: {success:.1%} | "
                  f"ETA: {eta_min:.0f}m")
        
        return True
    
    def _on_training_end(self) -> None:
        elapsed = time.time() - self.start_time
        print(f"\n{'='*60}")
        print(f"Training complete!")
        print(f"  Total timesteps: {self.num_timesteps:,}")
        print(f"  Duration: {elapsed/60:.1f} minutes")
        print(f"  Average FPS: {self.num_timesteps/elapsed:.1f}")
        print(f"{'='*60}\n")


# Export
__all__ = ["RichProgressCallback", "ProgressCallback"]
