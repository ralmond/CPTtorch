# !diagnostics suppress=TRED, DATA, STATLIST, OMEGA, QQ, EMS, FACTORS, OPTIONS
globalVariables(c("TRED",     # Wrapped Redis instance
                  "DATA",     # Response data
                  "STATLIST", # List of statistics
                  "OMEGA",    # Omega matrix (logical)
                  "QQ",       # Q-matrix (logical)
                  "EMS",      # List of Evidence Models
                  "FACTORS",  # Proficiency Model factors
                  "OPTIONS")  # Control and logging hyperparameters
)

buildProficiencies <- function (factors, tred=TRED) {
  with_no_grad({
    cpt <- factors[[1]]
    prof <- cpt$getCPT()$reshape(cpt$fullDims)
    for (cpt in factors[-1]) {
      prof <- prof$mul(cpt$getCPT()$reshape(cpt$fullDims))
    }
    if (!is.null(tred))
      tred$SETt("CPT.prof",prof)
    prof
  })
}



scoreOne <- function(isubj,data=DATA,tred=TRED){
  with_no_grad({
    sm <- tred$GETt("CPT.prof")
    for (task in colnames(data)) {
      if (is.na(data[isubj,task])) next
      key <- paste("CPT",task,data[isubj,task],sep=".")
      em <- tred$GETt(key)
      sm <- sm$mul_(em)
    }
    sm$div_(torch_sum(sm))
  })
}

calcStats <- function(sm,isubj,statlist=STATLIST) {
  results <- with_no_grad(lapply(statlist,\(s) {s$calc(sm)}))
  names(results) <- names(statlist)
  as.data.frame(
    lapply(do.call("c",c(list(isubj=isubj),results)),
           \(x) ifelse(is.na(as.numeric(x)),x,as.numeric(x))))
}

scoreStats <- function(isubj,data=DATA,statlist=STATLIST,tred=TRED) {
  res <- scoreOne(isubj,data,tred) |>
    calcStats(isubj,statlist)
  res
}

expMatProf <- function (sm, omega=OMEGA,tred=TRED) {
  for (fact in rownames(omega)) {
    margin <- which(!omega[fact,])
    with_no_grad(tab <- sm$sum(margin))
    tred$PLUSt(paste("Dat",fact,sep="."),tab)
  }
}

expMatEvid <- function (sm, isubj, data=DATA, qq=QQ, tred=TRED) {
  for (task in colnames(data)) {
    if (is.na(data[isubj,task])) next
    margin <- which(!qq[task,])
    with_no_grad(tab <- sm$sum(margin))
    tred$PLUSt(paste("Dat",task,data[isubj,task],sep="."),tab)
  }
}
EStepScore <- function(isubj,data=DATA,omega=OMEGA,qq=QQ,tred=TRED) {
  tryCatch({
    gc()
    tred$red$reconnect()
    sm <- scoreOne(isubj,data,tred)
    expMatProf(sm,omega,tred)
    expMatEvid(sm,isubj,data,qq,tred)
  },
  error=function(e) list(paste("Estep Error",isubj),
                         conditionMessage(e),
                         conditionCall(e),
                         traceback())
  )
}


MstepEvid <- function (imod,ems=EMS,options=OPTIONS,tred=TRED) {
  cpt <- tred$GETm(paste("Mod",ems[[imod]],sep="."))
  cpt$setParams(tred$GETp(paste("Par",ems[[imod]],sep=".")))
  shp1 <- cpt$shp
  shp1[length(shp1)]<-1
  chunks <- lapply(1:length(cpt$stateNames),\(ichunk) {
    tag <- paste("Dat",cpt$child,ichunk,sep=".")
    tab <- tred$POPt(tag)
    tab1 <- tred$POPt(tag)
    while (!is.null(tab1)) {
      with_no_grad(tab <- tab$add_(tab1))
      tab1 <- tred$POPt(tag)
    }
    tab <- torch_reshape(tab,shp1)
  })
  dattab <- with_no_grad(torch_cat(chunks,length(shp1)))
  fit2table(cpt,dattab,options)
  tred$SETCHUNKS(cpt)
  params <- with_no_grad(cpt$params())
  tred$SETp(paste("Par",cpt$child,sep="."),params)
  lp <- as.numeric(with_no_grad(cpt$deviance(dattab)))
  tred$PLUSs("lp",lp)
  if (cpt$child %in% names(options$log)) {
    tred$PUSHp(paste("Log",cpt$child,sep="."),params)
    tred$PUSHs(paste("lp",cpt$child,sep="."),lp)
  }
}


MstepProf <- function(factors=FACTORS,options=OPTIONS,tred=TRED) {
  factors <- lapply(factors, \(factor) {
    fact <- tred$GETm(paste("Mod",factor,sep="."))
    fact$setParams(tred$GETp(paste("Par",factor,sep=".")))
    tag <- paste("Dat",fact$child,sep=".")
    tab <- tred$POPt(tag)
    tab1 <- tred$POPt(tag)
    while (!is.null(tab1)) {
      with_no_grad(tab <- tab$add_(tab1))
      tab1 <- tred$POPt(tag)
    }
    fit2table(fact,tab,options)
    params <- with_no_grad(fact$params())
    tred$SETp(paste("Par",fact$child,sep="."),params)
    lp <- as.numeric(with_no_grad(fact$deviance(tab)))
    tred$PLUSs("lp",lp)
    if (fact$child %in% names(options$log)) {
      tred$PUSHp(paste("Log",fact$child,sep="."),params)
      tred$PUSHs(paste("lp",fact$child,sep="."),lp)
    }
    fact
  })
  prof <- buildProficiencies(factors,tred)
}

### when first arg is zero, does MstepProf, otherwise MstepEvid
Mstep <- function(imod,ems=EMS,factors=FACTORS,options=OPTIONS,tred=TRED) {
  tryCatch({
    tred$red$reconnect()
    if (imod == 0)
      MstepProf(factors,options,tred)
    else
      MstepEvid(imod,ems,options,tred)
    NULL
  },
  error=function(e) list(paste("Mstep Error ",imod),
                         conditionMessage(e),
                         conditionCall(e),
                         traceback())
  )
}

calcLP <- function(tred=TRED) {
  lp <- 0
  lp1 <- tred$POPs("lp")
  while(!is.null(lp1)) {
    lp <- lp + lp1
    lp1 <- tred$POPs("lp")
  }
  lp
}

EMloop <- function(cl,data=DATA,ems=EMS,options=OPTIONS,tred=TRED) {
  ## Decode Options
  maxit <- options$maxit
  if (!is.numeric(maxit)) maxit
  tolerance <- options$tolerance
  if (!is.numeric(tolerance)) tolerance <- .0001
  progress <- options$progress
  if (!is.numeric(progress)) progress <- 10L

  lp0 <- -Inf
  nit <- 0L
  while (nit < maxit) {
    nit <- nit + 1L
    if ( (nit %% progress) ==0L)
      cat("Iteration ",nit," (",lp0,") \n")
    res <- parallel::clusterApply(cl,1:nrow(data),EStepScore)
    if (any(sapply(res,\(r) !is.null(r)))) {
      print(res[sapply(res,\(r) !is.null(r))])
    }
    res <- parallel::clusterApply(cl,0:length(ems),Mstep)
    if (any(sapply(res,\(r) !is.null(r)))) {
      print(res[sapply(res,\(r) !is.null(r))])
    }
    lp <- calcLP(tred)
    tred$PUSHs("Log.lp",lp)
    if (abs(lp-lp0)<tolerance) break
    lp0 <- lp
  }
  return (nit < maxit)
}
