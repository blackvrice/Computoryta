// ComputeCommandList — 기록 시점 검증
#include <format>

#include "Internal.hpp"

COMPUTORYTA_NAMESPACE_BEGIN
namespace detail {

std::vector<Command>& CommandListImpl::mutableCommands() {
    if (commands.use_count() > 1) {
        commands = std::make_shared<std::vector<Command>>(*commands);
    }
    return *commands;
}

namespace {

// view 를 검증하고 [offset, offset+size) 로 푼다. extraOffset · size 는 view 안의 상대 값.
ComputeResult<ResolvedView> resolve(const CommandListImpl& cl, const ComputeBufferView& v, u64 extraOffset, u64 size,
    ComputeBufferUsage required, const char* what) {
    if (!v.impl) {
        return makeError(ErrorCode::InvalidHandle, std::format("{}: empty buffer", what));
    }
    if (v.impl->device != cl.device) {
        return makeError(ErrorCode::InvalidArgument, std::format("{}: buffer '{}' belongs to a different device", what, v.impl->desc.debugName));
    }
    if (required != ComputeBufferUsage::None && !hasFlag(v.impl->desc.usage, required)) {
        return makeError(ErrorCode::InvalidArgument,
            std::format("{}: buffer '{}' lacks the required usage flag (0x{:x})", what, v.impl->desc.debugName, static_cast<u32>(required)));
    }
    const u64 bufSize = v.impl->desc.sizeBytes;
    if (v.offsetBytes > bufSize) {
        return makeError(ErrorCode::OutOfRange, std::format("{}: view offset {} beyond buffer size {}", what, v.offsetBytes, bufSize));
    }
    const u64 viewSize = v.sizeBytes == ComputeBufferView::kWholeSize ? bufSize - v.offsetBytes : v.sizeBytes;
    u64 viewEnd = 0;
    if (!checkedAdd(v.offsetBytes, viewSize, viewEnd)) {
        return makeError(ErrorCode::Overflow, std::format("{}: view range overflows", what));
    }
    if (viewEnd > bufSize) {
        return makeError(ErrorCode::OutOfRange, std::format("{}: view [{}, {}) beyond buffer size {}", what, v.offsetBytes, viewEnd, bufSize));
    }
    if (size == ComputeBufferView::kWholeSize) {
        if (extraOffset > viewSize) {
            return makeError(ErrorCode::OutOfRange, std::format("{}: offset {} beyond view size {}", what, extraOffset, viewSize));
        }
        size = viewSize - extraOffset;
    }
    u64 end = 0;
    if (!checkedAdd(extraOffset, size, end)) {
        return makeError(ErrorCode::Overflow, std::format("{}: range overflows", what));
    }
    if (end > viewSize) {
        return makeError(ErrorCode::OutOfRange,
            std::format("{}: range [{}, {}) beyond view size {} of buffer '{}'", what, extraOffset, end, viewSize, v.impl->desc.debugName));
    }
    return ResolvedView{v.impl, v.offsetBytes + extraOffset, size};
}

Status validateDispatch(const CommandListImpl& cl, const ComputeKernel& kernel, std::span<const ComputeBufferView> buffers,
    std::span<const std::byte> constants, std::vector<ResolvedView>& out) {
    if (!kernel.valid()) {
        return makeError(ErrorCode::InvalidHandle, "dispatch: empty kernel");
    }
    const auto& k = *kernel.impl();
    if (k.device != cl.device) {
        return makeError(ErrorCode::InvalidArgument, std::format("dispatch: kernel '{}' belongs to a different device", k.name));
    }
    if (buffers.size() != k.bufferCount) {
        return makeError(ErrorCode::InvalidArgument,
            std::format("dispatch: kernel '{}' expects {} buffers, got {}", k.name, k.bufferCount, buffers.size()));
    }
    if (constants.size() != k.constantBytes) {
        return makeError(ErrorCode::InvalidArgument,
            std::format("dispatch: kernel '{}' expects {} constant bytes, got {}", k.name, k.constantBytes, constants.size()));
    }
    out.clear();
    out.reserve(buffers.size());
    for (const auto& b : buffers) {
        auto r = resolve(cl, b, 0, ComputeBufferView::kWholeSize, ComputeBufferUsage::Storage, "dispatch");
        if (!r) {
            return std::unexpected(r.error());
        }
        if (r->size == 0) {
            return makeError(ErrorCode::InvalidArgument, "dispatch: zero-sized buffer binding");
        }
        out.push_back(std::move(*r));
    }
    return ok();
}

Status validateGroups(const DeviceCore& dev, const KernelImpl& k, DispatchSize g) {
    if (g.x == 0 || g.y == 0 || g.z == 0) {
        return makeError(ErrorCode::InvalidArgument, std::format("dispatch: kernel '{}' zero dispatch size ({}, {}, {})", k.name, g.x, g.y, g.z));
    }
    const auto& lim = dev.info.caps.maxDispatchGroups;
    if (g.x > lim[0] || g.y > lim[1] || g.z > lim[2]) {
        return makeError(ErrorCode::InvalidArgument, std::format("dispatch: kernel '{}' dispatch ({}, {}, {}) exceeds device limit ({}, {}, {})",
                                                         k.name, g.x, g.y, g.z, lim[0], lim[1], lim[2]));
    }
    return ok();
}

} // namespace
} // namespace detail

using detail::Command;
using detail::resolve;

Status ComputeCommandList::copyBuffer(const ComputeBufferView& src, const ComputeBufferView& dst, u64 sizeBytes) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeCommandList: empty handle");
    }
    return detail::guarded([&]() -> Status {
        auto s = resolve(*m_impl, src, 0, sizeBytes, ComputeBufferUsage::CopySrc, "copyBuffer(src)");
        if (!s) {
            return std::unexpected(s.error());
        }
        auto d = resolve(*m_impl, dst, 0, sizeBytes, ComputeBufferUsage::CopyDst, "copyBuffer(dst)");
        if (!d) {
            return std::unexpected(d.error());
        }
        if (s->size != d->size) {
            return makeError(ErrorCode::InvalidArgument, "copyBuffer: source and destination sizes differ");
        }
        if (s->buffer == d->buffer && s->offset < d->offset + d->size && d->offset < s->offset + s->size) {
            return makeError(ErrorCode::InvalidArgument, "copyBuffer: overlapping ranges in the same buffer");
        }
        if (s->size == 0) {
            return ok();
        }
        Command c;
        c.type = CommandType::CopyBuffer;
        c.src = std::move(*s);
        c.dst = std::move(*d);
        m_impl->mutableCommands().push_back(std::move(c));
        return ok();
    });
}

Status ComputeCommandList::copyBuffer(const ComputeBuffer& src, u64 srcOffset, const ComputeBuffer& dst, u64 dstOffset, u64 sizeBytes) {
    return copyBuffer(src.view(srcOffset, sizeBytes), dst.view(dstOffset, sizeBytes), sizeBytes);
}

Status ComputeCommandList::fillBuffer(const ComputeBufferView& dst, u32 value) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeCommandList: empty handle");
    }
    return detail::guarded([&]() -> Status {
        auto d = resolve(*m_impl, dst, 0, ComputeBufferView::kWholeSize, ComputeBufferUsage::CopyDst, "fillBuffer");
        if (!d) {
            return std::unexpected(d.error());
        }
        if (d->offset % 4 != 0 || d->size % 4 != 0) {
            return makeError(ErrorCode::InvalidArgument, "fillBuffer: offset and size must be multiples of 4");
        }
        if (d->size == 0) {
            return ok();
        }
        Command c;
        c.type = CommandType::FillBuffer;
        c.dst = std::move(*d);
        c.fillValue = value;
        m_impl->mutableCommands().push_back(std::move(c));
        return ok();
    });
}

Status ComputeCommandList::writeBuffer(const ComputeBufferView& dst, u64 offsetBytes, std::span<const std::byte> data) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeCommandList: empty handle");
    }
    return detail::guarded([&]() -> Status {
        auto d = resolve(*m_impl, dst, offsetBytes, data.size(), ComputeBufferUsage::CopyDst, "writeBuffer");
        if (!d) {
            return std::unexpected(d.error());
        }
        if (data.empty()) {
            return ok();
        }
        Command c;
        c.type = CommandType::WriteBuffer;
        c.dst = std::move(*d);
        c.data.assign(data.begin(), data.end());
        m_impl->mutableCommands().push_back(std::move(c));
        return ok();
    });
}

Status ComputeCommandList::readBuffer(const ComputeBufferView& src, u64 offsetBytes, std::span<std::byte> out) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeCommandList: empty handle");
    }
    return detail::guarded([&]() -> Status {
        auto s = resolve(*m_impl, src, offsetBytes, out.size(), ComputeBufferUsage::CopySrc, "readBuffer");
        if (!s) {
            return std::unexpected(s.error());
        }
        if (out.empty()) {
            return ok();
        }
        Command c;
        c.type = CommandType::ReadBuffer;
        c.src = std::move(*s);
        c.readTarget = out.data();
        m_impl->mutableCommands().push_back(std::move(c));
        return ok();
    });
}

Status ComputeCommandList::dispatch(const ComputeKernel& kernel, std::span<const ComputeBufferView> buffers,
    std::span<const std::byte> constants, DispatchSize groups) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeCommandList: empty handle");
    }
    return detail::guarded([&]() -> Status {
        Command c;
        COMPUTORYTA_TRY(detail::validateDispatch(*m_impl, kernel, buffers, constants, c.bindings));
        COMPUTORYTA_TRY(detail::validateGroups(*m_impl->device, *kernel.impl(), groups));
        c.type = CommandType::Dispatch;
        c.kernel = kernel.impl();
        c.constants.assign(constants.begin(), constants.end());
        c.groups = groups;
        m_impl->mutableCommands().push_back(std::move(c));
        return ok();
    });
}

Status ComputeCommandList::dispatchIndirect(const ComputeKernel& kernel, std::span<const ComputeBufferView> buffers,
    std::span<const std::byte> constants, const ComputeBufferView& args) {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeCommandList: empty handle");
    }
    if (!m_impl->device->info.caps.indirectDispatch) {
        return makeError(ErrorCode::Unsupported, "dispatchIndirect: not supported by this device");
    }
    return detail::guarded([&]() -> Status {
        Command c;
        COMPUTORYTA_TRY(detail::validateDispatch(*m_impl, kernel, buffers, constants, c.bindings));
        auto a = resolve(*m_impl, args, 0, 12, ComputeBufferUsage::Indirect, "dispatchIndirect(args)");
        if (!a) {
            return std::unexpected(a.error());
        }
        if (a->offset % 4 != 0) {
            return makeError(ErrorCode::InvalidArgument, "dispatchIndirect: args offset must be a multiple of 4");
        }
        c.type = CommandType::DispatchIndirect;
        c.kernel = kernel.impl();
        c.constants.assign(constants.begin(), constants.end());
        c.src = std::move(*a);
        m_impl->mutableCommands().push_back(std::move(c));
        return ok();
    });
}

Status ComputeCommandList::barrier() {
    if (!m_impl) {
        return makeError(ErrorCode::InvalidHandle, "ComputeCommandList: empty handle");
    }
    return detail::guarded([&]() -> Status {
        Command c;
        c.type = CommandType::Barrier;
        m_impl->mutableCommands().push_back(std::move(c));
        return ok();
    });
}

void ComputeCommandList::reset() {
    if (m_impl) {
        m_impl->commands = std::make_shared<std::vector<Command>>();
    }
}

usize ComputeCommandList::commandCount() const noexcept { return m_impl ? m_impl->commands->size() : 0; }

COMPUTORYTA_NAMESPACE_END
