from alphazero.games.base import Game
from alphazero.games.connect4 import Connect4

GAMES: dict[str, type[Game]] = {"connect4": Connect4}
