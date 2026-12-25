from vllm.model_executor.models.config import Qwen4ExpForConditionalGenerationConfig


_QWEN4_EXP_SPECULATIVE_METHOD_ERROR = (
    "Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers"
)
_QWEN4_EXP_PATCH_MARK = "_ascend_qwen4_exp_speculative_patch"


def _install_qwen4_exp_speculative_patch() -> None:
    """Relax the Qwen4Exp draft gate exactly once.

    The installed wrapper resolves the upstream callable through its closure
    instead of a module global, so re-executing this module cannot turn the
    wrapper into its own upstream (RecursionError). The attribute mark makes
    repeated installs a no-op.
    """

    current = Qwen4ExpForConditionalGenerationConfig.verify_and_update_config
    if getattr(current, _QWEN4_EXP_PATCH_MARK, False):
        return

    def _ascend_qwen4_exp_verify_and_update_config(vllm_config, _upstream=current) -> None:
        spec_config = getattr(vllm_config, "speculative_config", None)
        draft_model_config = getattr(spec_config, "draft_model_config", None)
        draft_architectures = getattr(draft_model_config, "architectures", None) or ()
        is_dflash2 = getattr(spec_config, "method", None) == "dflash" and "DFlash2DraftModel" in draft_architectures
        if not is_dflash2:
            _upstream(vllm_config)
            return

        try:
            _upstream(vllm_config)
        except NotImplementedError as exc:
            # This is the final check in the pinned upstream implementation. Match
            # its full message so newer or unrelated validation failures still fail.
            if str(exc) != _QWEN4_EXP_SPECULATIVE_METHOD_ERROR:
                raise

    setattr(_ascend_qwen4_exp_verify_and_update_config, _QWEN4_EXP_PATCH_MARK, True)
    Qwen4ExpForConditionalGenerationConfig.verify_and_update_config = staticmethod(
        _ascend_qwen4_exp_verify_and_update_config
    )


_install_qwen4_exp_speculative_patch()
