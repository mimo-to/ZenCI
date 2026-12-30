from payledger.models import InsufficientFundsError


class AccountBook:
    """In-memory double-entry balance book for transfer accounts."""

    def __init__(self, initial_balances: dict[str, int]) -> None:
        self._balances = dict(initial_balances)

    def balance_of(self, account_id: str) -> int:
        return self._balances.get(account_id, 0)

    def post(self, source_account: str, destination_account: str, amount_cents: int) -> None:
        if source_account == destination_account:
            raise ValueError("source and destination accounts must differ")
        if self.balance_of(source_account) < amount_cents:
            raise InsufficientFundsError(f"insufficient funds in {source_account}")
        self._balances[source_account] = self.balance_of(source_account) - amount_cents
        self._balances[destination_account] = self.balance_of(destination_account) + amount_cents
