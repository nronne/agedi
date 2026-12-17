import rich_click as click


@click.command(name="convert-mattergen")
@click.argument("checkpoint", type=click.Path(exists=True, dir_okay=False))
@click.argument("output", type=click.Path(file_okay=False))
def convert_mattergen(checkpoint: str, output: str) -> None:
    """Convert a MatterGen CHECKPOINT to an AGeDi model directory OUTPUT.

    The result works like a trained model, e.g. ``agedi sample OUTPUT -a train``.
    Only MatterGen's unconditional models are supported.
    """
    from agedi.functional import convert_mattergen as convert

    path = convert(checkpoint, output)
    click.echo(f"Wrote {path}")
