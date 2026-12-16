# !diagnostics suppress=self,private,super

deviance_loss <- function(datatab,cpt,ccbias=0,bin_eps=2^-35) {
  datatab <- torch_reshape(datatab,dim(cpt))$add(cpt,ccbias)
  cpt$add(bin_eps)$log()$mul(datatab)$sum()$mul(-2)
}
penalty_fun = function(params,which,bias,device=CPTtorch::CPTtorch_device()) {
  if (!is.null(params[[which]]))
    params[[which]]$square()$sum()$mul(bias)
  else
    torch_tensor(0,torch_double(),device=device)
}

build_loss_fun <- function (ccbias,penalties,bin_eps=2^-35,
                            device=CPTtorch_device()) {
  function(dattab,cpt,params) {
    result <- deviance_loss(dattab,cpt,ccbias)
    for (ipar in names(penalties)) {
      result <- result$add(
        penalty_fun(params,ipar,penalties[[ipar]],
                    device=device)
      )
    }
    result
  }
}

### CPT_Model ----

CPT_Model <- nn_module(
    classname="CPT_Model",
#    inherit=nn_Module,
    rule=NULL,
    link=NULL,
    ccbias=10,
    bin_eps=2^-35,
    optimizer=NULL,
    oconstructor="optim_adam",
    oparams=list(lr=.1),
    lossfn=NULL,
    device=NULL,
    child=character(),
    marginDims=NULL,
    fullDims=NULL,
    initialize = function(ruletype,linktype,parents=list(),states=character(),
                          QQ=TRUE,guess=NA,slip=NA,
                          high2low=FALSE,device=CPTtorch::CPTtorch_device()) {
      self$parentVals <- parents
      self$stateNames <- states
      self$device <- device
      link <- getLink(linktype)
      if (is.null(link)) abort("Unknown link type",linktype)
      self$link <- link$new(length(states),guess,slip,high2low,
                            device=device)

      rule <- getRule(ruletype)
      if (is.null(rule)) abort("Unknown rule type",ruletype)
      self$rule <- rule$new(self$parentVals,
                            self$link$etWidth(),
                            QQ,high2low,device=device)
    },
    forward = function () {
      private$cpt <- self$link$forward(self$rule$forward())
      private$chunks <- NULL
      private$cpt
    },
    train = function(mode=TRUE) {
      super$train(mode)
      private$cpt <- NULL
    },
    numparams = function () {
      length(self$rule$aVec) + length(self$rule$bVec) +
        length(self$link$sVec) + length(self$link$guessP) +
        length(self$link$slipP)
    },
    params = function() {
      plist <- list(
      aVec=self$rule$aVec,bVec=self$rule$bVec,
      sVec=self$link$sVec,gP=self$link$guessP,
      sP=self$link$slipP)
      plist[!sapply(plist,is.null)]
    },
    setParams = function(plist) {
      if (!is.null(plist$aVec))
        self$rule$aVec <- nn_parameter(as_torch_tensor(plist$aVec,self$device))
      if (!is.null(plist$bVec))
        self$rule$bVec <- nn_parameter(as_torch_tensor(plist$bVec,self$device))
      if (!is.null(plist$sVec))
        self$link$sVec <- nn_parameter(as_torch_tensor(plist$sVec,self$device))
      if (!is.null(plist$gP))
        self$link$guessP <- nn_parameter(as_torch_tensor(plist$gP,self$device))
      if (!is.null(plist$sP))
        self$link$slipP <- nn_parameter(as_torch_tensor(plist$sP,self$device))
      self
    },
    AIC = function(datatab) {
      as_array(self$deviance(datatab)) + 2*self$numparams()
    },
    getCPT = function () {
      if (is.null(private$cpt)) self$forward()
      private$cpt$reshape(private$shape)
    },
    cptBuiltp = function () {
      !is.null(private$cpt)
    },
    getCPTframe = function () {
      if (is.null(private$cpt)) self$forward()
      if (length(self$parentNames)==0L) {
        frame <- data.frame(as_array(private$cpt))
        names(frame) <- self$statenames
      } else {
        frame <- data.frame(cartesian_prod(self$parentStates),
                            as_array(private$cpt))
        if (is.character(self$parentNames))
          names(frame) <- c(self$parentNames,self$stateNames)
        else
          names(frame) <- c(names(self$parentNames),self$stateNames)
      }
      frame
    },
    getETframe = function () {
      if (is.null(self$rule)) return(NULL)
      frame <- self$rule$getETframe()
      if (length(self$parentNames)!=0L) {
        if (is.character(self$parentNames))
          names(frame) <- c(self$parentNames,self$stateNames[1L:self$link$etWidth()])
        else
          names(frame) <- c(names(self$parentNames),self$stateNames[1L:self$link$etWidth()])
      }
      frame
    },
    deviance=function(dattab) {
      deviance_loss(dattab,self$forward(),self$ccbias,self$bin_eps)
    },
    buildOptimizer = function() {
      self$cache <- NULL
      self$lossfn <-
        jit_trace(build_loss_fun(self$ccbias,
                                 self$penalties,
                                 self$bin_eps,
                                 device=self$device),
          torch_ones(self$shp,device=self$device),
          self$forward(),
          self$params())
      self$optimizer <-
        do.call(self$oconstructor,
                c(list(self$params()),self$oparams))
      self$optimizer
    },
    step = function (datatab,r=1L) {
      if (is.null(self$optimizer)) self$buildOptimizer()
      if (is.null(self$lossfn)) {
        self$cache <- NULL
        self$lossfn <-
        jit_trace(build_loss_fun(self$ccbias,self$penalties),
          datatab,self$forward(),self$params())
      }
      for (rr in 1:r) {
        self$optimizer$zero_grad()
        self$lossfn(dattab=datatab,self$forward(),
                    self$params())$backward(retain_graph=TRUE)
        self$optimizer$step()
      }
      self$cache <- NULL
      self$deviance(datatab)
    },
    setProfOrder = function(proficiencies) {
      if (!self$child %in% proficiencies) {
        proficiencies <- c(proficiencies,self$child)
      }
      frame <- c(self$parentNames,self$child)
      wvars <- match(frame,proficiencies)
      if (any(is.na(wvars))) {
        stop("Unrecognized variable",frame[which(is.na(wvars))])
      }
      if (!all(c(wvars[-1],Inf)>wvars)) {
        warning("Frame (",paste(frame,sep=", "),") is not in canonical order.")
      }
      self$fullDims <- rep(1,length(proficiencies))
      self$fullDims[wvars] <- self$shp
      self$marginDims <- (1:length(proficiencies))[-wvars]
    },
    getChunks=function() {
      if (is.null(private$chunks)) {
        fullDims <- self$fullDims
        chunks <- self$getCPT()$reshape(fullDims)$
          chunk(fullDims[length(fullDims)],length(fullDims))
        private$chunks <- lapply(chunks,\(chunk) {
          chunk$reshape(fullDims[-length(fullDims)])
        })
      }
      private$chunks
    },
    private=list(
        parents=list(),
        states=character(),
        shape=c(1L,1L),
        cpt=NULL,
        chunks=NULL,
        pbias=list(aVec=NULL,bVec=NULL,sVec=NULL,
                     gP=NULL,sP=NULL)
    ),
    active=list(
        aMat = function (value) {
          if (missing(value)) return(self$rule$aMat)
          self$rule$aMat <- value
          private$cpt <- NULL
          private$chunks <- NULL
          invisible(self)
        },
        bMat = function (value) {
          if (missing(value)) return(self$rule$bMat)
          self$rule$bMat <- value
          private$cpt <- NULL
          private$chunks <- NULL
          invisible(self)
        },
        linkScale = function(value) {
          if (missing(value)) return (self$link$linkScale)
          self$link$linkScale <- value
          private$cpt <- NULL
          private$chunks <- NULL
          invisible(self)
        },
        slip = function(value) {
          if (missing(value)) return (self$link$slip)
          if (xor(is.na(value),is.null(self$link$slip))) {
            self$optimizer <- NULL
            self$lossfn <- NULL
          }
          self$link$slip <- value
          private$cpt <- NULL
          private$chunks <- NULL
          invisible(self)
        },
        guess = function(value) {
          if (missing(value)) return (self$link$guess)
          if (xor(is.na(value),is.null(self$link$guess))) {
            self$optimizer <- NULL
            self$lossfn <- NULL
          }
          self$link$guess <- value
          private$cpt <- NULL
          private$chunks <- NULL
          invisible(self)
        },
        parentVals = function (value) {
          if (missing(value)) return(private$parents)
          private$parents <- as_Tvallist(value)
          private$shape <- c(sapply(private$parents,length),
                             private$shape[length(private$shape)])
          if (!is.null(self$rule)) self$rule$setParents(private$parents)
          self$lossfn <- NULL
          self$optimizer <- NULL
          private$cpt <- NULL
          private$chunks <- NULL
          invisible(self)
        },
        parentNames = function () {
          names(private$parents)
        },
        parentStates = function() {
          lapply(private$parents,names)
        },
        stateNames = function (value) {
          if (missing(value)) return(private$states)
          if (length(private$states) != length(value)) {
            self$optimizer <- NULL
            self$lossfn <- NULL
          }
          private$states <- value

          private$shape[length(private$shape)] <- length(value)
          if (!is.null(self$link)) {
            self$link$K <- length(value)
            if (!is.null(self$rule))
              self$rule$setDim(K=self$link$etWidth())
          }
          private$cpt <- NULL
          private$chunks <- NULL
          invisible(self)
        },
        shp = function() {
          as.numeric(private$shape)
        },
        QQ = function (value) {
          if (is.null(self$rule)) return(NULL)
          if (missing(value)) return(self$rule$QQ)
          self$rule$QQ <- value
          self$lossfn <- NULL
          self$optimizer <- NULL
          private$cpt <- NULL
          invisible(self)
        },
        high2low = function(value) {
          if (missing(value)) return(self$link$high2low)
          if (!is.logical(value))
            abort("High2low field must be a logical value.")
          self$optimizer <- NULL
          self$lossfn <- NULL
          private$cpt <- NULL
          self$link$high2low <- value
          self$rule$high2low <- value
        },
        penalties=function(value) {
          if (missing(value))
            return(private$pbias[!sapply(private$pbias, is.null)])
          if (!is.list(value))
            stop("Value must be a list.")
          private$pbias <- value
        }
    )
)

fit2table<- function(model,dattab,
                     options=list(
                       mit=100L,tolerance=.0001,
                       stepit=1L,plog=NULL)) {
  ## Decode Options
  mit <- options$mit
  if (!is.numeric(mit)) mit <- 100L
  stepit <- options$stepit
  if (!is.numeric(stepit)) stepit <- 1L
  tolerance <- options$tolerance
  if (!is.numeric(tolerance)) tolerance <- .0001
  log <- options$plog[[model$child]]

  rit <- 0L
  model$buildOptimizer()
  dev <- as.numeric(model$deviance(dattab))
  if (!is.null(log)) {
    cat("Cycle:",rit,"Deviance:",dev,"\n")
    for (pname in log) {
      print(pname)
      if (pname=="cpt")
        print(model$getCPT())
      else
        print(model$params()[[pname]])
    }
  }
  while (rit < mit) {
    olddev <- dev
    dev <- as.numeric(model$step(dattab,stepit))
    rit <- rit+stepit
    if (!is.null(log)) {
      cat("Cycle:",rit,"Deviance:",dev,"\n")
      for (pname in log) {
        print(pname)
        if (pname=="cpt")
          print(model$getCPT())
        else
          print(model$params()[[pname]])
      }
    }
    if (abs(olddev-dev) < tolerance) break
  }
  return (rit < mit)
}

