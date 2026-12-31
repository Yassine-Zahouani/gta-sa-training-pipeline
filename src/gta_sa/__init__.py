"""GTA San Andreas integration boundary.

Importing this package never launches, attaches to, or modifies the game.
"""

from .protocol import ActionCommand, Observation, ProtocolError

__all__ = ["ActionCommand", "Observation", "ProtocolError"]
